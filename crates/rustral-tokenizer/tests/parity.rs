//! Golden-fixture parity tests for `rustral-tokenizer`.

use std::fs;
use std::path::PathBuf;

use serde::Deserialize;
use serde_json::Value;
use tempfile::tempdir;

use rustral_tokenizer::{render_chat_template, train_bpe, ChatOptions, Message, RustralTokenizer};

#[derive(Debug, Deserialize)]
struct FixtureFile {
    chat: Vec<ChatCase>,
    encode: Vec<EncodeCase>,
    special: SpecialCase,
}

#[derive(Debug, Deserialize)]
struct ChatCase {
    name: String,
    messages: Vec<Message>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    add_generation_prompt: bool,
    #[serde(default)]
    open_thinking: bool,
    text: String,
    ids: Vec<u32>,
}

#[derive(Debug, Deserialize)]
struct EncodeCase {
    text: String,
    ids: Vec<u32>,
}

#[derive(Debug, Deserialize)]
struct SpecialCase {
    bos: u32,
    eos: u32,
    pad: u32,
    vocab: usize,
}

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures")
}

fn load_fixture_cases() -> FixtureFile {
    let path = fixtures_dir().join("tokenizer_cases.json");
    let raw = fs::read_to_string(&path).expect("read fixtures/tokenizer_cases.json");
    serde_json::from_str(&raw).expect("parse fixtures/tokenizer_cases.json")
}

#[test]
fn special_ids_and_vocab_size_match_fixture() {
    let cases = load_fixture_cases();
    let tok = RustralTokenizer::from_dir(fixtures_dir()).expect("load tokenizer from fixtures");

    assert_eq!(tok.bos_id(), cases.special.bos);
    assert_eq!(tok.eos_id(), cases.special.eos);
    assert_eq!(tok.pad_id(), cases.special.pad);
    assert_eq!(tok.vocab_size(), cases.special.vocab);
    assert_eq!(tok.vocab_size(), 6400);

    // Loading directly from tokenizer.json should agree on special IDs and vocab size.
    let from_file = RustralTokenizer::from_file(fixtures_dir().join("tokenizer.json"))
        .expect("load tokenizer from file");
    assert_eq!(from_file.bos_id(), cases.special.bos);
    assert_eq!(from_file.eos_id(), cases.special.eos);
    assert_eq!(from_file.pad_id(), cases.special.pad);
    assert_eq!(from_file.vocab_size(), cases.special.vocab);
}

#[test]
fn encode_cases_match_fixture() {
    let cases = load_fixture_cases();
    let tok = RustralTokenizer::from_dir(fixtures_dir()).expect("load tokenizer from fixtures");

    assert!(!cases.encode.is_empty());
    for case in &cases.encode {
        let got = tok
            .encode(&case.text, false)
            .expect("encode fixture string");
        assert_eq!(got, case.ids, "encode mismatch for text {:?}", case.text);
        let decoded = tok.decode(&got, false).expect("decode ids");
        assert_eq!(decoded, case.text, "decode round-trip mismatch");
    }
}

#[test]
fn chat_cases_match_fixture_text_and_ids() {
    let cases = load_fixture_cases();
    let tok = RustralTokenizer::from_dir(fixtures_dir()).expect("load tokenizer from fixtures");

    assert!(!cases.chat.is_empty());
    for case in &cases.chat {
        let opts = ChatOptions {
            tools: case.tools.clone(),
            add_generation_prompt: case.add_generation_prompt,
            open_thinking: case.open_thinking,
        };
        let rendered = tok
            .apply_chat_template(&case.messages, &opts)
            .expect("render chat template");
        assert_eq!(
            rendered, case.text,
            "chat template text mismatch for case '{}'",
            case.name
        );

        let ids = tok
            .encode(&rendered, false)
            .expect("encode rendered chat prompt");
        assert_eq!(
            ids, case.ids,
            "chat token ID mismatch for case '{}'",
            case.name
        );
    }
}

#[test]
fn custom_minijinja_template_supports_pycompat_and_tojson() {
    let template = "{%- for m in messages -%}[{{ m.role }}:{{ m.content.strip() }}]{%- endfor -%}\
                    {%- if tools -%}|{{ tools[0] | tojson }}{%- endif -%}";
    let messages = vec![Message::user("  hello  "), Message::assistant("world\n")];
    let tools = Some(vec![serde_json::json!({"type": "fn", "name": "ping"})]);
    let rendered = render_chat_template(
        template,
        &messages,
        &ChatOptions {
            tools,
            add_generation_prompt: false,
            open_thinking: false,
        },
    )
    .expect("render custom minijinja template");
    assert_eq!(
        rendered,
        "[user:hello][assistant:world]|{\"type\": \"fn\", \"name\": \"ping\"}"
    );
}

#[test]
fn train_bpe_assigns_special_token_ids_first() {
    let dir = tempdir().expect("create tempdir");
    let corpus_path = dir.path().join("corpus.jsonl");
    let mut lines = String::new();
    for i in 0..200 {
        lines.push_str(&format!(
            "{{\"text\": \"hello world sample number {i} testing byte level bpe tokenization\"}}\n"
        ));
    }
    fs::write(&corpus_path, lines).expect("write corpus");

    let out_dir = dir.path().join("trained_tok");
    let specials = vec![
        "<|endoftext|>".to_owned(),
        "<|im_start|>".to_owned(),
        "<|im_end|>".to_owned(),
    ];
    let tok = train_bpe(&[&corpus_path], 300, &specials, &out_dir).expect("train bpe");

    assert_eq!(tok.token_to_id("<|endoftext|>"), Some(0));
    assert_eq!(tok.token_to_id("<|im_start|>"), Some(1));
    assert_eq!(tok.token_to_id("<|im_end|>"), Some(2));
    assert_eq!(tok.pad_id(), 0);
    assert_eq!(tok.bos_id(), 1);
    assert_eq!(tok.eos_id(), 2);
    assert!(tok.vocab_size() <= 300);

    let reloaded = RustralTokenizer::from_dir(&out_dir).expect("reload trained tokenizer");
    let ids = reloaded.encode("hello world", false).expect("encode");
    let decoded = reloaded.decode(&ids, false).expect("decode");
    assert_eq!(decoded, "hello world");
}
