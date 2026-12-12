//! OpenAI-compatible HTTP request and response wire schemas.

use rustral_tokenizer::Message;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Result, ServeError};

/// Default sampling temperature when omitted in a chat completion request.
pub const DEFAULT_TEMPERATURE: f64 = 0.7;
/// Default nucleus sampling threshold when omitted in a chat completion request.
pub const DEFAULT_TOP_P: f64 = 0.92;
/// Default repetition penalty (`1.0` = disabled).
pub const DEFAULT_REPETITION_PENALTY: f64 = 1.0;

/// Stop sequence specification accepted by `POST /v1/chat/completions`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StopCondition {
    /// Single stop string.
    Single(String),
    /// List of stop strings.
    Multiple(Vec<String>),
}

impl StopCondition {
    /// Converts the stop condition into a list of non-empty stop strings.
    pub fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) => {
                if s.is_empty() {
                    Vec::new()
                } else {
                    vec![s]
                }
            }
            Self::Multiple(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
        }
    }
}

/// Request payload for `POST /v1/chat/completions`.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    /// Target model identifier.
    pub model: String,
    /// Conversation messages in OpenAI / MiniMind chat format.
    pub messages: Vec<Message>,
    /// Optional function/tool definitions injected into the chat template.
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    /// Whether to stream Server-Sent Events (`text/event-stream`). Defaults to `false`.
    #[serde(default)]
    pub stream: bool,
    /// Maximum number of completion tokens to generate.
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Softmax temperature (`0.0` uses greedy decoding).
    #[serde(default)]
    pub temperature: Option<f64>,
    /// Nucleus sampling threshold in `(0.0, 1.0]`.
    #[serde(default)]
    pub top_p: Option<f64>,
    /// Optional top-k sampling cutoff (`0` disables).
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Optional repetition penalty (`> 0.0`, `1.0` disables).
    #[serde(default)]
    pub repetition_penalty: Option<f64>,
    /// Optional deterministic RNG seed.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Optional stop sequence or list of stop sequences.
    #[serde(default)]
    pub stop: Option<StopCondition>,
    /// MiniMind extension: leave `<think>\n` open in the assistant generation prompt.
    #[serde(default)]
    pub open_thinking: Option<bool>,
    /// Optional compatibility map (`chat_template_kwargs.open_thinking` / `enable_thinking`).
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
}

impl ChatCompletionRequest {
    /// Resolves whether thinking mode should be opened in the generation prompt.
    pub fn resolved_open_thinking(&self) -> bool {
        if let Some(open) = self.open_thinking {
            return open;
        }
        if let Some(kwargs) = &self.chat_template_kwargs {
            let open = kwargs
                .get("open_thinking")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let enable = kwargs
                .get("enable_thinking")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            return open || enable;
        }
        false
    }

    /// Validates all request parameters, returning [`ServeError::InvalidRequest`] on failure.
    pub fn validate(&self, default_max_tokens: usize) -> Result<ValidatedParams> {
        if self.model.trim().is_empty() {
            return Err(ServeError::InvalidRequest(
                "`model` must be a non-empty string".to_owned(),
            ));
        }
        if self.messages.is_empty() {
            return Err(ServeError::InvalidRequest(
                "`messages` must contain at least one message".to_owned(),
            ));
        }
        for (idx, msg) in self.messages.iter().enumerate() {
            if msg.role.trim().is_empty() {
                return Err(ServeError::InvalidRequest(format!(
                    "`messages[{idx}].role` must be non-empty"
                )));
            }
        }

        let max_tokens = self.max_tokens.unwrap_or(default_max_tokens);
        if max_tokens == 0 {
            return Err(ServeError::InvalidRequest(
                "`max_tokens` must be greater than 0".to_owned(),
            ));
        }

        let temperature = self.temperature.unwrap_or(DEFAULT_TEMPERATURE);
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(ServeError::InvalidRequest(format!(
                "`temperature` must be finite and >= 0.0, got {temperature}"
            )));
        }

        let top_p = self.top_p.unwrap_or(DEFAULT_TOP_P);
        if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
            return Err(ServeError::InvalidRequest(format!(
                "`top_p` must be finite and in (0.0, 1.0], got {top_p}"
            )));
        }

        let repetition_penalty = self
            .repetition_penalty
            .unwrap_or(DEFAULT_REPETITION_PENALTY);
        if !repetition_penalty.is_finite() || repetition_penalty <= 0.0 {
            return Err(ServeError::InvalidRequest(format!(
                "`repetition_penalty` must be finite and > 0.0, got {repetition_penalty}"
            )));
        }

        Ok(ValidatedParams {
            max_tokens,
            temperature,
            top_p,
            top_k: self.top_k.unwrap_or(0),
            repetition_penalty,
            seed: self.seed,
            stop: self
                .stop
                .clone()
                .map(StopCondition::into_vec)
                .unwrap_or_default(),
            open_thinking: self.resolved_open_thinking(),
        })
    }
}

/// Validated generation settings derived from [`ChatCompletionRequest`].
#[derive(Debug, Clone)]
pub struct ValidatedParams {
    /// Maximum completion tokens to generate (`>= 1`).
    pub max_tokens: usize,
    /// Softmax temperature (`>= 0.0`).
    pub temperature: f64,
    /// Nucleus sampling threshold in `(0.0, 1.0]`.
    pub top_p: f64,
    /// Top-k cutoff (`0` disables).
    pub top_k: usize,
    /// Repetition penalty (`> 0.0`).
    pub repetition_penalty: f64,
    /// Optional caller-provided RNG seed.
    pub seed: Option<u64>,
    /// Normalized non-empty stop sequences.
    pub stop: Vec<String>,
    /// Whether the prompt leaves `<think>\n` open.
    pub open_thinking: bool,
}

/// Health check response for `GET /health`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    /// Always `"ok"` when the server is ready.
    pub status: String,
    /// Identifier of the loaded model.
    pub model: String,
}

/// Model list response for `GET /v1/models`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelsResponse {
    /// Always `"list"`.
    pub object: String,
    /// Available model descriptors.
    pub data: Vec<ModelObject>,
}

/// Single model entry in [`ModelsResponse`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelObject {
    /// Model identifier.
    pub id: String,
    /// Always `"model"`.
    pub object: String,
    /// Unix timestamp in seconds.
    pub created: u64,
    /// Owner label (`"rustral"`).
    pub owned_by: String,
}

/// Non-streaming response for `POST /v1/chat/completions`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    /// Unique completion identifier (`chatcmpl-<uuid>`).
    pub id: String,
    /// Always `"chat.completion"`.
    pub object: String,
    /// Unix timestamp in seconds.
    pub created: u64,
    /// Model name echoed in the response.
    pub model: String,
    /// Completion choices (single choice at index 0).
    pub choices: Vec<ChatChoice>,
    /// Prompt, completion, and total token counts.
    pub usage: Usage,
}

/// Single choice inside [`ChatCompletionResponse`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChoice {
    /// Choice index (`0`).
    pub index: usize,
    /// Generated assistant message.
    pub message: AssistantMessage,
    /// One of `"stop"`, `"length"`, or `"tool_calls"`.
    pub finish_reason: String,
}

/// Assistant message returned in a non-streaming completion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssistantMessage {
    /// Always `"assistant"`.
    pub role: String,
    /// Plain assistant content (excluding `<think>` and `<tool_call>` blocks).
    pub content: String,
    /// Extracted `<think>...</think>` reasoning content, when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Structured tool calls extracted from `<tool_call>...</tool_call>`, when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

/// Token usage summary for a completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    /// Number of tokens in the formatted prompt.
    pub prompt_tokens: usize,
    /// Number of newly generated tokens.
    pub completion_tokens: usize,
    /// Sum of `prompt_tokens` and `completion_tokens`.
    pub total_tokens: usize,
}

/// Structured tool call returned in non-streaming responses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Unique tool call identifier (`call_<uuid>`).
    pub id: String,
    /// Always `"function"`.
    #[serde(rename = "type")]
    pub call_type: String,
    /// Function name and JSON-encoded arguments string.
    pub function: ToolCallFunction,
}

/// Structured tool call delta returned in streaming SSE chunks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaToolCall {
    /// Zero-based index of the tool call within the assistant response.
    pub index: usize,
    /// Unique tool call identifier (`call_<uuid>`).
    pub id: String,
    /// Always `"function"`.
    #[serde(rename = "type")]
    pub call_type: String,
    /// Function name and JSON-encoded arguments string.
    pub function: ToolCallFunction,
}

/// Function name and serialized JSON arguments inside a tool call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallFunction {
    /// Invoked function name.
    pub name: String,
    /// JSON-serialized arguments string.
    pub arguments: String,
}

/// Streaming SSE chunk for `POST /v1/chat/completions` (`stream: true`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChunk {
    /// Unique completion identifier (`chatcmpl-<uuid>`).
    pub id: String,
    /// Always `"chat.completion.chunk"`.
    pub object: String,
    /// Unix timestamp in seconds.
    pub created: u64,
    /// Model name echoed in the chunk.
    pub model: String,
    /// Choice deltas (single choice at index 0).
    pub choices: Vec<ChunkChoice>,
}

/// Single choice inside [`ChatCompletionChunk`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkChoice {
    /// Choice index (`0`).
    pub index: usize,
    /// Incremental delta fields.
    pub delta: ChunkDelta,
    /// `None` while streaming, or `"stop"` / `"length"` / `"tool_calls"` on the final chunk.
    pub finish_reason: Option<String>,
}

/// Incremental delta payload inside [`ChunkChoice`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChunkDelta {
    /// Sent on the initial chunk (`"assistant"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// Incremental plain assistant content.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Incremental reasoning content extracted from `<think>...</think>`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Completed structured tool calls emitted as soon as `</tool_call>` closes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<DeltaToolCall>>,
}
