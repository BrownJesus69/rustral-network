//! OpenAI-compatible HTTP inference server for Rustral Network (`rustral-serve`).
//!
//! Exposes `GET /health`, `GET /v1/models`, and `POST /v1/chat/completions` (both streaming
//! SSE and non-streaming JSON) over a dedicated FIFO inference worker thread, with an
//! incremental `<tool_call>` and `<think>` parser that prevents tool calls from leaking into
//! `delta.content` (fixing upstream MiniMind issue #878).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use std::fs;
use std::path::{Path, PathBuf};

use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use rustral_model::{RustralConfig, RustralModel};
use rustral_tokenizer::RustralTokenizer;

pub mod api;
pub mod decoder;
pub mod error;
pub mod sampling;
pub mod server;
mod sse;
pub mod tool_parser;
pub mod worker;

pub use api::{
    AssistantMessage, ChatChoice, ChatCompletionChunk, ChatCompletionRequest,
    ChatCompletionResponse, ChunkChoice, ChunkDelta, DeltaToolCall, HealthResponse, ModelObject,
    ModelsResponse, StopCondition, ToolCall, ToolCallFunction, Usage,
};
pub use error::{ApiErrorBody, ApiErrorDetail, Result, ServeError};
pub use sampling::ModelTokenSource;
pub use server::{router, AppState};
pub use tool_parser::{ParseEvent, ParsedToolCall, ToolCallParser};
pub use worker::{GenerationParams, StopReason, TokenSource};

/// Configuration for loading a Rustral model and starting the HTTP server via [`serve`].
#[derive(Debug, Clone)]
pub struct ServeConfig {
    /// Path to the model `.safetensors` weights file.
    pub weights: PathBuf,
    /// Path to the model configuration JSON file ([`RustralConfig`]).
    pub config: PathBuf,
    /// Path to a directory containing `tokenizer.json` (and optional `tokenizer_config.json`),
    /// or directly to a `tokenizer.json` file.
    pub tokenizer_dir: PathBuf,
    /// Bind host/IP address (e.g. `"127.0.0.1"` or `"0.0.0.0"`).
    pub host: String,
    /// Bind TCP port (e.g. `8998`).
    pub port: u16,
    /// Maximum number of queued requests waiting behind the active inference request.
    pub max_queue: usize,
    /// Default `max_tokens` applied when a client request omits `max_tokens`.
    pub default_max_tokens: usize,
    /// Target `candle_core::Device` (e.g. `Device::Cpu`).
    pub device: Device,
}

/// Loads the model weights, config, and tokenizer specified by `config` and constructs
/// a ready-to-serve [`AppState`].
pub fn load_state(config: &ServeConfig) -> Result<AppState> {
    let cfg_json = fs::read_to_string(&config.config)?;
    let model_cfg: RustralConfig = serde_json::from_str(&cfg_json)?;
    model_cfg.validate()?;

    let weight_bytes = fs::read(&config.weights)?;
    let vb = VarBuilder::from_buffered_safetensors(weight_bytes, DType::F32, &config.device)?;
    let model = RustralModel::new(&model_cfg, vb)?;

    let tokenizer = load_tokenizer(&config.tokenizer_dir)?;
    let model_id = derive_model_id(&config.weights);

    tracing::info!(
        model = %model_id,
        device = ?config.device,
        vocab_size = model_cfg.vocab_size,
        max_queue = config.max_queue,
        default_max_tokens = config.default_max_tokens,
        "loaded rustral model for serving"
    );

    AppState::from_token_source(
        model_id,
        tokenizer,
        Box::new(ModelTokenSource::new(model)),
        config.max_queue,
        config.default_max_tokens,
    )
}

/// Loads the model from `config` and runs the OpenAI-compatible HTTP server until shutdown.
pub async fn serve(config: ServeConfig) -> Result<()> {
    let state = load_state(&config)?;
    let app = router(state);
    let addr = format!("{}:{}", config.host, config.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!(address = %addr, "listening for OpenAI-compatible HTTP requests");
    axum::serve(listener, app).await?;
    Ok(())
}

fn load_tokenizer(path: &Path) -> Result<RustralTokenizer> {
    if path.is_file() {
        return Ok(RustralTokenizer::from_file(path)?);
    }
    if path.join("tokenizer_config.json").is_file() {
        Ok(RustralTokenizer::from_dir(path)?)
    } else {
        Ok(RustralTokenizer::from_file(path.join("tokenizer.json"))?)
    }
}

fn derive_model_id(weights: &Path) -> String {
    weights
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| "rustral".to_owned())
}
