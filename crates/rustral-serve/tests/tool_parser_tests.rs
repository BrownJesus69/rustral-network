//! Unit/property tests for the incremental `<tool_call>` and `<think>` parser.

use std::sync::{Arc, Mutex};

use rustral_serve::{ParseEvent, ParsedToolCall, ToolCallParser};
use serde_json::Value;

fn run_chunks(chunks: &[&str], open_thinking: bool) -> (String, String, Vec<ParsedToolCall>) {
    let mut parser = ToolCallParser::with_open_thinking(open_thinking);
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut calls = Vec::new();

    for chunk in chunks {
        for ev in parser.push(chunk) {
            match ev {
                ParseEvent::Content(s) => content.push_str(&s),
                ParseEvent::Reasoning(s) => reasoning.push_str(&s),
                ParseEvent::ToolCall(tc) => calls.push(tc),
            }
        }
    }
    for ev in parser.finish() {
        match ev {
            ParseEvent::Content(s) => content.push_str(&s),
            ParseEvent::Reasoning(s) => reasoning.push_str(&s),
            ParseEvent::ToolCall(tc) => calls.push(tc),
        }
    }
    (content, reasoning, calls)
}

#[test]
fn single_tool_call_all_2way_and_3way_byte_splits_never_leak() {
    let sample =
        "Hello <tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";

    // Every possible 2-way byte split.
    for split in 0..=sample.len() {
        let (a, b) = sample.split_at(split);
        let (content, reasoning, calls) = run_chunks(&[a, b], false);
        assert_eq!(content, "Hello ", "leaked content at 2-way split {split}");
        assert!(
            !content.contains("<tool_call>") && !content.contains("get_weather"),
            "tool tag or JSON leaked at 2-way split {split}: {content:?}"
        );
        assert!(reasoning.is_empty());
        assert_eq!(calls.len(), 1, "expected 1 call at 2-way split {split}");
        assert_eq!(calls[0].index, 0);
        assert!(calls[0].id.starts_with("call_"));
        assert_eq!(calls[0].name, "get_weather");
        let parsed_args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(parsed_args, serde_json::json!({"city": "Paris"}));
    }

    // Single-byte chunks (worst-case streaming granularity).
    let byte_chunks: Vec<&str> = (0..sample.len()).map(|i| &sample[i..i + 1]).collect();
    let (content, _, calls) = run_chunks(&byte_chunks, false);
    assert_eq!(content, "Hello ");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "get_weather");

    // Exhaustive 3-way byte splits for a shorter representative sample.
    let short = "Hi <tool_call>{\"name\":\"f\",\"arguments\":{\"a\":1}}</tool_call>!";
    for i in 0..=short.len() {
        for j in i..=short.len() {
            let c1 = &short[..i];
            let c2 = &short[i..j];
            let c3 = &short[j..];
            let (content, reasoning, calls) = run_chunks(&[c1, c2, c3], false);
            assert_eq!(content, "Hi !", "leaked content at 3-way split ({i}, {j})");
            assert!(reasoning.is_empty());
            assert_eq!(calls.len(), 1, "expected 1 call at 3-way split ({i}, {j})");
            assert_eq!(calls[0].index, 0);
            assert_eq!(calls[0].name, "f");
            let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
            assert_eq!(args, serde_json::json!({"a": 1}));
        }
    }
}

#[test]
fn two_tool_calls_in_one_response() {
    let chunks = [
        "Checking both. <tool",
        "_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_",
        "call><tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"tz\": \"CET\"}}\n</tool_call>",
    ];
    let (content, reasoning, calls) = run_chunks(&chunks, false);
    assert_eq!(content, "Checking both. ");
    assert!(reasoning.is_empty());
    assert_eq!(calls.len(), 2);

    assert_eq!(calls[0].index, 0);
    assert!(calls[0].id.starts_with("call_"));
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(
        serde_json::from_str::<Value>(&calls[0].arguments).unwrap(),
        serde_json::json!({"city": "Paris"})
    );

    assert_eq!(calls[1].index, 1);
    assert!(calls[1].id.starts_with("call_"));
    assert_ne!(calls[0].id, calls[1].id);
    assert_eq!(calls[1].name, "get_time");
    assert_eq!(
        serde_json::from_str::<Value>(&calls[1].arguments).unwrap(),
        serde_json::json!({"tz": "CET"})
    );
}

struct WarnCapture(Arc<Mutex<Vec<String>>>);

impl tracing::Subscriber for WarnCapture {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        *metadata.level() <= tracing::Level::WARN
    }

    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        if *event.metadata().level() <= tracing::Level::WARN {
            struct MsgVisitor(String);
            impl tracing::field::Visit for MsgVisitor {
                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    self.0.push_str(&format!("{}={:?} ", field.name(), value));
                }
            }
            let mut visitor = MsgVisitor(String::new());
            event.record(&mut visitor);
            self.0.lock().unwrap().push(visitor.0);
        }
    }

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

#[test]
fn malformed_json_in_tool_call_falls_back_to_content_and_logs_warning() {
    let logs = Arc::new(Mutex::new(Vec::new()));
    let subscriber = WarnCapture(Arc::clone(&logs));

    let (content, reasoning, calls) = tracing::subscriber::with_default(subscriber, || {
        run_chunks(
            &["Before <tool_call>{not valid json}</tool_call> after"],
            false,
        )
    });

    assert_eq!(
        content,
        "Before <tool_call>{not valid json}</tool_call> after"
    );
    assert!(reasoning.is_empty());
    assert!(calls.is_empty());

    let recorded = logs.lock().unwrap();
    assert!(
        !recorded.is_empty(),
        "expected a warning log for malformed tool_call JSON"
    );
    assert!(
        recorded
            .iter()
            .any(|line| line.contains("malformed JSON inside <tool_call>")),
        "unexpected warning logs: {recorded:?}"
    );
}

#[test]
fn held_back_partial_tag_flushed_as_content_at_end_of_stream() {
    let mut parser = ToolCallParser::new();

    let first = parser.push("Hello <tool");
    assert_eq!(first, vec![ParseEvent::Content("Hello ".to_owned())]);

    let flushed = parser.finish();
    assert_eq!(flushed, vec![ParseEvent::Content("<tool".to_owned())]);
}

#[test]
fn think_block_splits_into_reasoning_and_strips_from_content() {
    // Explicit <think>...</think> split across chunk boundaries.
    let (content, reasoning, calls) = run_chunks(
        &[
            "<thi",
            "nk>\nLet me reason about ",
            "this.</thi",
            "nk>\n\nThe answer is 42.",
        ],
        false,
    );
    assert_eq!(reasoning, "Let me reason about this.");
    assert_eq!(content, "The answer is 42.");
    assert!(calls.is_empty());

    // open_thinking = true starts directly in reasoning mode and supports a tool call after </think>.
    let (content, reasoning, calls) = run_chunks(
        &[
            "Need weather data.</th",
            "ink>\n\n<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Tokyo\"}}\n</tool_call>",
        ],
        true,
    );
    assert_eq!(reasoning, "Need weather data.");
    assert_eq!(content, "");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "weather");
    assert_eq!(
        serde_json::from_str::<Value>(&calls[0].arguments).unwrap(),
        serde_json::json!({"city": "Tokyo"})
    );
}
