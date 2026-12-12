//! Axum router, shared [`AppState`], and OpenAI-compatible HTTP handlers.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::{FromRequest, Request, State};
use axum::response::sse::{KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use rand::Rng;
use rustral_tokenizer::{ChatOptions, RustralTokenizer};
use serde::de::DeserializeOwned;
use uuid::Uuid;

use crate::api::{
    AssistantMessage, ChatChoice, ChatCompletionRequest, ChatCompletionResponse, HealthResponse,
    ModelObject, ModelsResponse, ToolCall, ToolCallFunction, Usage,
};
use crate::error::{Result, ServeError};
use crate::sse::CompletionSseStream;
use crate::tool_parser::{ParseEvent, ParsedToolCall};
use crate::worker::{
    GenerationParams, GenerationStream, InferenceRequest, TokenSource, WorkerEvent, WorkerHandle,
};

/// Shared server state passed to [`router`].
#[derive(Debug, Clone)]
pub struct AppState {
    model_id: String,
    created: u64,
    default_max_tokens: usize,
    tokenizer: Arc<RustralTokenizer>,
    worker: WorkerHandle,
}

impl AppState {
    /// Builds [`AppState`] around a tokenizer and any [`TokenSource`] implementation
    /// (such as [`crate::ModelTokenSource`] in production or a scripted mock in tests).
    pub fn from_token_source(
        model_id: impl Into<String>,
        tokenizer: RustralTokenizer,
        source: Box<dyn TokenSource>,
        max_queue: usize,
        default_max_tokens: usize,
    ) -> Result<Self> {
        if default_max_tokens == 0 {
            return Err(ServeError::InvalidRequest(
                "`default_max_tokens` must be greater than 0".to_owned(),
            ));
        }
        let tokenizer = Arc::new(tokenizer);
        let worker = WorkerHandle::spawn(source, Arc::clone(&tokenizer), max_queue)?;
        Ok(Self {
            model_id: model_id.into(),
            created: unix_timestamp(),
            default_max_tokens,
            tokenizer,
            worker,
        })
    }

    /// Returns the advertised model identifier.
    pub fn model_id(&self) -> &str {
        &self.model_id
    }
}

/// Builds the Axum [`Router`] exposing `/health`, `/v1/models`, and `/v1/chat/completions`.
pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .with_state(state)
}

struct ApiJson<T>(T);

impl<S, T> FromRequest<S> for ApiJson<T>
where
    S: Send + Sync,
    T: DeserializeOwned,
{
    type Rejection = ServeError;

    async fn from_request(req: Request, state: &S) -> std::result::Result<Self, Self::Rejection> {
        let bytes = Bytes::from_request(req, state).await.map_err(|err| {
            ServeError::InvalidRequest(format!("failed to read request body: {err}"))
        })?;
        let parsed = serde_json::from_slice::<T>(&bytes).map_err(|err| {
            ServeError::InvalidRequest(format!("invalid JSON request body: {err}"))
        })?;
        Ok(Self(parsed))
    }
}

async fn health_handler(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok".to_owned(),
        model: state.model_id.clone(),
    })
}

async fn models_handler(State(state): State<AppState>) -> Json<ModelsResponse> {
    Json(ModelsResponse {
        object: "list".to_owned(),
        data: vec![ModelObject {
            id: state.model_id.clone(),
            object: "model".to_owned(),
            created: state.created,
            owned_by: "rustral".to_owned(),
        }],
    })
}

async fn chat_completions_handler(
    State(state): State<AppState>,
    ApiJson(req): ApiJson<ChatCompletionRequest>,
) -> Result<Response> {
    let validated = req.validate(state.default_max_tokens)?;
    let tools = req.tools.filter(|t| !t.is_empty());
    let chat_opts = ChatOptions {
        tools,
        add_generation_prompt: true,
        open_thinking: validated.open_thinking,
    };

    let prompt = state
        .tokenizer
        .apply_chat_template(&req.messages, &chat_opts)?;
    let prompt_tokens = state.tokenizer.encode(&prompt, false)?;
    let prompt_token_count = prompt_tokens.len();

    let seed = validated
        .seed
        .unwrap_or_else(|| rand::rng().random::<u64>());
    let params = GenerationParams {
        max_tokens: validated.max_tokens,
        temperature: validated.temperature,
        top_p: validated.top_p,
        top_k: validated.top_k,
        repetition_penalty: validated.repetition_penalty,
        seed,
        eos_token_id: state.tokenizer.eos_id(),
    };

    let stream = state.worker.try_submit(InferenceRequest {
        prompt_tokens,
        params,
        stop_sequences: validated.stop,
        open_thinking: validated.open_thinking,
    })?;

    let completion_id = format!("chatcmpl-{}", Uuid::new_v4());
    let created = unix_timestamp();
    let model = req.model;

    if req.stream {
        let sse = Sse::new(CompletionSseStream::new(
            stream,
            completion_id,
            created,
            model,
        ))
        .keep_alive(KeepAlive::default());
        Ok(sse.into_response())
    } else {
        let response =
            collect_non_stream(stream, completion_id, created, model, prompt_token_count).await?;
        Ok(Json(response).into_response())
    }
}

async fn collect_non_stream(
    mut stream: GenerationStream,
    id: String,
    created: u64,
    model: String,
    prompt_tokens: usize,
) -> Result<ChatCompletionResponse> {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    let mut finish_reason: &'static str = "stop";
    let mut completion_tokens: usize = 0;

    while let Some(event) = stream.rx.recv().await {
        match event {
            WorkerEvent::Parsed(ParseEvent::Content(text)) => content.push_str(&text),
            WorkerEvent::Parsed(ParseEvent::Reasoning(text)) => reasoning.push_str(&text),
            WorkerEvent::Parsed(ParseEvent::ToolCall(call)) => {
                tool_calls.push(into_tool_call(call));
            }
            WorkerEvent::Done {
                finish_reason: reason,
                completion_tokens: count,
            } => {
                finish_reason = reason;
                completion_tokens = count;
                stream.cancel_guard.mark_completed();
                break;
            }
            WorkerEvent::Error(msg) => {
                stream.cancel_guard.mark_completed();
                return Err(ServeError::Internal(msg));
            }
        }
    }

    let message = AssistantMessage {
        role: "assistant".to_owned(),
        content,
        reasoning_content: if reasoning.is_empty() {
            None
        } else {
            Some(reasoning)
        },
        tool_calls: if tool_calls.is_empty() {
            None
        } else {
            Some(tool_calls)
        },
    };

    Ok(ChatCompletionResponse {
        id,
        object: "chat.completion".to_owned(),
        created,
        model,
        choices: vec![ChatChoice {
            index: 0,
            message,
            finish_reason: finish_reason.to_owned(),
        }],
        usage: Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        },
    })
}

fn into_tool_call(call: ParsedToolCall) -> ToolCall {
    ToolCall {
        id: call.id,
        call_type: "function".to_owned(),
        function: ToolCallFunction {
            name: call.name,
            arguments: call.arguments,
        },
    }
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
