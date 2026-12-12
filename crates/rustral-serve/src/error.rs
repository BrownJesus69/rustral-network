//! Error types and OpenAI-compatible HTTP error responses for `rustral-serve`.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Serialize;
use thiserror::Error;

/// Convenience result alias for `rustral-serve`.
pub type Result<T> = std::result::Result<T, ServeError>;

/// Errors produced by `rustral-serve` configuration, request validation, or inference.
#[derive(Debug, Error)]
pub enum ServeError {
    /// Client supplied an invalid request payload or parameter.
    #[error("invalid request: {0}")]
    InvalidRequest(String),

    /// Inference worker queue is at capacity; caller should retry later.
    #[error("inference queue is full: {0}")]
    QueueFull(String),

    /// Underlying model error from `rustral-model`.
    #[error("model error: {0}")]
    Model(#[from] rustral_model::ModelError),

    /// Underlying tensor/backend error from `candle-core`.
    #[error("tensor error: {0}")]
    Candle(#[from] candle_core::Error),

    /// Underlying tokenizer or chat template error from `rustral-tokenizer`.
    #[error("tokenizer error: {0}")]
    Tokenizer(#[from] rustral_tokenizer::TokenizerError),

    /// Filesystem or network I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization failure on server-side files.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Internal worker or runtime failure.
    #[error("internal server error: {0}")]
    Internal(String),
}

/// Top-level OpenAI-style error JSON wrapper: `{"error": {...}}`.
#[derive(Debug, Clone, Serialize)]
pub struct ApiErrorBody {
    /// Structured error details.
    pub error: ApiErrorDetail,
}

/// OpenAI-style error detail payload.
#[derive(Debug, Clone, Serialize)]
pub struct ApiErrorDetail {
    /// Human-readable description of the failure.
    pub message: String,
    /// Broad error category (e.g. `"invalid_request_error"` or `"server_error"`).
    #[serde(rename = "type")]
    pub error_type: &'static str,
    /// Machine-readable error code (e.g. `"invalid_request"` or `"queue_full"`).
    pub code: &'static str,
}

impl ServeError {
    /// Maps this error to its HTTP status code and OpenAI-style JSON error body.
    pub fn into_api_error(&self) -> (StatusCode, ApiErrorBody) {
        let (status, error_type, code) = match self {
            Self::InvalidRequest(_) => (
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_request",
            ),
            Self::QueueFull(_) => (
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "queue_full",
            ),
            Self::Model(_)
            | Self::Candle(_)
            | Self::Tokenizer(_)
            | Self::Io(_)
            | Self::Json(_)
            | Self::Internal(_) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "internal_error",
            ),
        };
        (
            status,
            ApiErrorBody {
                error: ApiErrorDetail {
                    message: self.to_string(),
                    error_type,
                    code,
                },
            },
        )
    }
}

impl IntoResponse for ServeError {
    fn into_response(self) -> Response {
        let (status, body) = self.into_api_error();
        if status.is_server_error() && status != StatusCode::SERVICE_UNAVAILABLE {
            tracing::error!(error = %self, "request failed with internal error");
        }
        (status, Json(body)).into_response()
    }
}
