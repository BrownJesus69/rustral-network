//! In-process HTTP integration tests for endpoints, streaming SSE, and tool/thinking output.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use candle_core::{DType, Device};
use candle_nn::{VarBuilder, VarMap};
use http_body_util::BodyExt;
use rustral_model::{RustralConfig, RustralModel};
use rustral_serve::{
    router, AppState, ChatCompletionChunk, ChatCompletionResponse, GenerationParams,
    HealthResponse, ModelTokenSource, ModelsResponse, Result, StopReason, TokenSource,
};
use rustral_tokenizer::RustralTokenizer;
use serde_json::Value;
use tower::ServiceExt;

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures")
}

fn load_fixture_tokenizer() -> RustralTokenizer {
    RustralTokenizer::from_file(fixtures_dir().join("tokenizer.json")).unwrap()
}

fn build_tiny_model(vocab_size: usize) -> RustralModel {
    let device = Device::Cpu;
    let mut cfg = RustralConfig::new(32, 1, false);
    cfg.vocab_size = vocab_size;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 8;
    cfg.intermediate_size = 64;
    cfg.max_position_embeddings = 256;

    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    RustralModel::new(&cfg, vb).unwrap()
}

struct ScriptedTokenSource {
    tokens: Vec<u32>,
    end_with_eos: bool,
}

impl TokenSource for ScriptedTokenSource {
    fn generate_tokens(
        &self,
        _prompt_tokens: &[u32],
        params: &GenerationParams,
        cancelled: &AtomicBool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<StopReason> {
        for (emitted, &tok) in self.tokens.iter().enumerate() {
            if cancelled.load(Ordering::Acquire) {
                return Ok(StopReason::Cancelled);
            }
            if emitted >= params.max_tokens {
                return Ok(StopReason::MaxTokens);
            }
            if tok == params.eos_token_id {
                return Ok(StopReason::Eos);
            }
            if !on_token(tok) {
                return Ok(StopReason::Cancelled);
            }
        }
        if self.end_with_eos {
            Ok(StopReason::Eos)
        } else {
            Ok(StopReason::MaxTokens)
        }
    }
}

fn post_json(uri: &str, body: &str) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_owned()))
        .unwrap()
}

fn parse_sse_events(body: &str) -> Vec<String> {
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(ToOwned::to_owned)
        .collect()
}

#[tokio::test]
async fn health_models_and_tiny_model_non_stream_and_stream() {
    let tokenizer = load_fixture_tokenizer();
    let model = build_tiny_model(tokenizer.vocab_size());
    let state = AppState::from_token_source(
        "rustral-tiny",
        tokenizer,
        Box::new(ModelTokenSource::new(model)),
        4,
        32,
    )
    .unwrap();
    let app = router(state);

    // GET /health
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let health: HealthResponse =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(health.status, "ok");
    assert_eq!(health.model, "rustral-tiny");

    // GET /v1/models
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let models: ModelsResponse =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(models.object, "list");
    assert_eq!(models.data.len(), 1);
    assert_eq!(models.data[0].id, "rustral-tiny");

    // (a) Non-stream request returns valid JSON with usage and finish_reason.
    let req_body = serde_json::json!({
        "model": "rustral-tiny",
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": false,
        "max_tokens": 5,
        "temperature": 0.0,
        "seed": 7
    });
    let resp = app
        .clone()
        .oneshot(post_json("/v1/chat/completions", &req_body.to_string()))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let completion: ChatCompletionResponse =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(completion.object, "chat.completion");
    assert!(completion.id.starts_with("chatcmpl-"));
    assert_eq!(completion.choices.len(), 1);
    assert_eq!(completion.choices[0].message.role, "assistant");
    assert!(matches!(
        completion.choices[0].finish_reason.as_str(),
        "stop" | "length" | "tool_calls"
    ));
    assert!(completion.usage.prompt_tokens > 0);
    assert!(completion.usage.completion_tokens <= 5);
    assert_eq!(
        completion.usage.total_tokens,
        completion.usage.prompt_tokens + completion.usage.completion_tokens
    );

    // (b) Stream request yields SSE lines ending in [DONE] and each chunk parses as JSON.
    let stream_body = serde_json::json!({
        "model": "rustral-tiny",
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": true,
        "max_tokens": 5,
        "temperature": 0.0,
        "seed": 7
    });
    let resp = app
        .oneshot(post_json("/v1/chat/completions", &stream_body.to_string()))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let raw = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    let events = parse_sse_events(&raw);
    assert!(events.len() >= 3, "expected SSE events, got {events:?}");
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));

    let mut saw_finish = false;
    for data in &events[..events.len() - 1] {
        let chunk: ChatCompletionChunk = serde_json::from_str(data).unwrap();
        assert_eq!(chunk.object, "chat.completion.chunk");
        if chunk.choices[0].finish_reason.is_some() {
            saw_finish = true;
        }
    }
    assert!(saw_finish, "expected final chunk with finish_reason");
}

#[tokio::test]
async fn scripted_stream_and_non_stream_match_for_think_and_tool_calls() {
    let tokenizer = load_fixture_tokenizer();
    let scripted_text = "<think>\nChecking city weather.</think>\n\nHello <tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
    let tokens = tokenizer.encode(scripted_text, false).unwrap();

    let state = AppState::from_token_source(
        "scripted",
        tokenizer,
        Box::new(ScriptedTokenSource {
            tokens,
            end_with_eos: true,
        }),
        4,
        128,
    )
    .unwrap();
    let app = router(state);

    let non_stream_req = serde_json::json!({
        "model": "scripted",
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "stream": false,
        "max_tokens": 128
    });
    let resp = app
        .clone()
        .oneshot(post_json(
            "/v1/chat/completions",
            &non_stream_req.to_string(),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let non_stream: ChatCompletionResponse =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(non_stream.choices[0].finish_reason, "tool_calls");
    assert_eq!(non_stream.choices[0].message.content, "Hello ");
    assert_eq!(
        non_stream.choices[0].message.reasoning_content.as_deref(),
        Some("Checking city weather.")
    );
    let ns_calls = non_stream.choices[0].message.tool_calls.as_ref().unwrap();
    assert_eq!(ns_calls.len(), 1);
    assert_eq!(ns_calls[0].function.name, "get_weather");
    assert_eq!(
        serde_json::from_str::<Value>(&ns_calls[0].function.arguments).unwrap(),
        serde_json::json!({"city": "Paris"})
    );

    let stream_req = serde_json::json!({
        "model": "scripted",
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "stream": true,
        "max_tokens": 128
    });
    let resp = app
        .oneshot(post_json("/v1/chat/completions", &stream_req.to_string()))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let raw = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    let events = parse_sse_events(&raw);
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));

    let mut streamed_content = String::new();
    let mut streamed_reasoning = String::new();
    let mut streamed_calls = Vec::new();
    let mut final_reason = None;
    for data in &events[..events.len() - 1] {
        let chunk: ChatCompletionChunk = serde_json::from_str(data).unwrap();
        let choice = &chunk.choices[0];
        if let Some(c) = &choice.delta.content {
            assert!(
                !c.contains("<tool_call>") && !c.contains("get_weather"),
                "tool call leaked into delta.content: {c:?}"
            );
            streamed_content.push_str(c);
        }
        if let Some(r) = &choice.delta.reasoning_content {
            streamed_reasoning.push_str(r);
        }
        if let Some(tcs) = &choice.delta.tool_calls {
            streamed_calls.extend(tcs.clone());
        }
        if choice.finish_reason.is_some() {
            final_reason = choice.finish_reason.clone();
        }
    }

    assert_eq!(streamed_content, non_stream.choices[0].message.content);
    assert_eq!(
        streamed_reasoning,
        non_stream.choices[0]
            .message
            .reasoning_content
            .as_deref()
            .unwrap()
    );
    assert_eq!(final_reason.as_deref(), Some("tool_calls"));
    assert_eq!(streamed_calls.len(), 1);
    assert_eq!(streamed_calls[0].index, 0);
    assert_eq!(streamed_calls[0].function.name, "get_weather");
    assert_eq!(
        serde_json::from_str::<Value>(&streamed_calls[0].function.arguments).unwrap(),
        serde_json::json!({"city": "Paris"})
    );
}
