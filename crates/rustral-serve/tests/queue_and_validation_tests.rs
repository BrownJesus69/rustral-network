//! Integration tests for queue saturation (503), disconnect cancellation, validation (400),
//! stop sequences, UTF-8 incremental decoding, and safetensors loading via `ServeConfig`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use candle_core::{DType, Device};
use candle_nn::{VarBuilder, VarMap};
use http_body_util::BodyExt;
use rustral_model::{RustralConfig, RustralModel};
use rustral_serve::{
    load_state, router, AppState, ChatCompletionResponse, GenerationParams, Result, ServeConfig,
    StopReason, TokenSource,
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

fn build_tiny_model(vocab_size: usize) -> (RustralConfig, VarMap, RustralModel) {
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
    let model = RustralModel::new(&cfg, vb).unwrap();
    (cfg, varmap, model)
}

struct ScriptedTokenSource {
    tokens: Vec<u32>,
}

impl TokenSource for ScriptedTokenSource {
    fn generate_tokens(
        &self,
        _prompt_tokens: &[u32],
        params: &GenerationParams,
        cancelled: &AtomicBool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<StopReason> {
        for &tok in self.tokens.iter().take(params.max_tokens) {
            if cancelled.load(Ordering::Acquire) {
                return Ok(StopReason::Cancelled);
            }
            if tok == params.eos_token_id {
                return Ok(StopReason::Eos);
            }
            if !on_token(tok) {
                return Ok(StopReason::Cancelled);
            }
        }
        Ok(StopReason::Eos)
    }
}

struct BlockingTokenSource {
    started: Arc<Barrier>,
    release: Arc<AtomicBool>,
    cancelled_seen: Arc<AtomicBool>,
    steps_taken: Arc<AtomicUsize>,
    token_id: u32,
}

impl TokenSource for BlockingTokenSource {
    fn generate_tokens(
        &self,
        _prompt_tokens: &[u32],
        params: &GenerationParams,
        cancelled: &AtomicBool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<StopReason> {
        self.started.wait();
        for _ in 0..params.max_tokens {
            while !self.release.load(Ordering::Acquire) {
                if cancelled.load(Ordering::Acquire) {
                    self.cancelled_seen.store(true, Ordering::Release);
                    return Ok(StopReason::Cancelled);
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            if cancelled.load(Ordering::Acquire) {
                self.cancelled_seen.store(true, Ordering::Release);
                return Ok(StopReason::Cancelled);
            }
            self.steps_taken.fetch_add(1, Ordering::Relaxed);
            if !on_token(self.token_id) {
                self.cancelled_seen.store(true, Ordering::Release);
                return Ok(StopReason::Cancelled);
            }
        }
        Ok(StopReason::Eos)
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

#[tokio::test]
async fn queue_full_returns_503_and_client_drop_cancels_worker() {
    let tokenizer = load_fixture_tokenizer();
    let tok_id = tokenizer.encode("hi", false).unwrap()[0];
    let started = Arc::new(Barrier::new(2));
    let release = Arc::new(AtomicBool::new(false));
    let cancelled_seen = Arc::new(AtomicBool::new(false));
    let steps_taken = Arc::new(AtomicUsize::new(0));

    let state = AppState::from_token_source(
        "blocking",
        tokenizer,
        Box::new(BlockingTokenSource {
            started: Arc::clone(&started),
            release: Arc::clone(&release),
            cancelled_seen: Arc::clone(&cancelled_seen),
            steps_taken: Arc::clone(&steps_taken),
            token_id: tok_id,
        }),
        0,
        32,
    )
    .unwrap();
    let app = router(state);

    let req_json = serde_json::json!({
        "model": "blocking",
        "messages": [{"role": "user", "content": "hold"}],
        "stream": false,
        "max_tokens": 16
    })
    .to_string();

    let app_first = app.clone();
    let body_first = req_json.clone();
    let first_task = tokio::spawn(async move {
        app_first
            .oneshot(post_json("/v1/chat/completions", &body_first))
            .await
            .unwrap()
    });

    tokio::task::spawn_blocking(move || started.wait())
        .await
        .unwrap();

    // (h) Full queue returns HTTP 503 with OpenAI-style error body.
    let resp_503 = app
        .oneshot(post_json("/v1/chat/completions", &req_json))
        .await
        .unwrap();
    assert_eq!(resp_503.status(), StatusCode::SERVICE_UNAVAILABLE);
    let err_json: Value =
        serde_json::from_slice(&resp_503.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(err_json["error"]["code"], "queue_full");
    assert_eq!(err_json["error"]["type"], "server_error");
    assert!(err_json["error"]["message"].is_string());

    // Dropping the in-flight client future cancels worker generation promptly.
    first_task.abort();
    let _ = first_task.await;

    for _ in 0..50 {
        if cancelled_seen.load(Ordering::Acquire) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        cancelled_seen.load(Ordering::Acquire),
        "worker did not observe client disconnect cancellation"
    );
    assert_eq!(steps_taken.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn bad_request_bodies_return_400_json_error() {
    let tokenizer = load_fixture_tokenizer();
    let state = AppState::from_token_source(
        "validation",
        tokenizer,
        Box::new(ScriptedTokenSource { tokens: Vec::new() }),
        2,
        32,
    )
    .unwrap();
    let app = router(state);

    let bad_bodies = [
        "{not valid json",
        "{}",
        r#"{"model": "", "messages": [{"role": "user", "content": "hi"}]}"#,
        r#"{"model": "x", "messages": []}"#,
        r#"{"model": "x", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}"#,
        r#"{"model": "x", "messages": [{"role": "user", "content": "hi"}], "temperature": -0.5}"#,
        r#"{"model": "x", "messages": [{"role": "user", "content": "hi"}], "top_p": 1.5}"#,
    ];

    for body in bad_bodies {
        let resp = app
            .clone()
            .oneshot(post_json("/v1/chat/completions", body))
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "expected 400 for body {body}"
        );
        let err_json: Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(err_json["error"]["type"], "invalid_request_error");
        assert_eq!(err_json["error"]["code"], "invalid_request");
        assert!(err_json["error"]["message"].is_string());
    }
}

#[tokio::test]
async fn stop_sequence_multibyte_utf8_and_safetensors_load_state() {
    let tokenizer = load_fixture_tokenizer();
    let tokens = tokenizer.encode("你好 world STOP trailing", false).unwrap();
    let state = AppState::from_token_source(
        "stopper",
        tokenizer,
        Box::new(ScriptedTokenSource { tokens }),
        2,
        64,
    )
    .unwrap();

    let req = serde_json::json!({
        "model": "stopper",
        "messages": [{"role": "user", "content": "go"}],
        "stream": false,
        "stop": "STOP"
    });
    let resp = router(state)
        .oneshot(post_json("/v1/chat/completions", &req.to_string()))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let completion: ChatCompletionResponse =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(completion.choices[0].message.content, "你好 world ");
    assert_eq!(completion.choices[0].finish_reason, "stop");

    // Verify ServeConfig + load_state loads a real safetensors checkpoint + config.json.
    let tmp = tempfile::tempdir().unwrap();
    let tok = load_fixture_tokenizer();
    let (cfg, varmap, _model) = build_tiny_model(tok.vocab_size());
    let cfg_path = tmp.path().join("config.json");
    let weights_path = tmp.path().join("tiny.safetensors");
    fs::write(&cfg_path, serde_json::to_string(&cfg).unwrap()).unwrap();
    varmap.save(&weights_path).unwrap();

    let serve_cfg = ServeConfig {
        weights: weights_path,
        config: cfg_path,
        tokenizer_dir: fixtures_dir(),
        host: "127.0.0.1".to_owned(),
        port: 0,
        max_queue: 2,
        default_max_tokens: 16,
        device: Device::Cpu,
    };
    let loaded_state = load_state(&serve_cfg).unwrap();
    assert_eq!(loaded_state.model_id(), "tiny");
}
