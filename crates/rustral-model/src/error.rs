//! Error types for `rustral-model`.

use thiserror::Error;

/// Errors returned by model construction, forward passes, loss computation, and generation.
#[derive(Debug, Error)]
pub enum ModelError {
    /// Underlying tensor or autograd error from `candle-core`.
    #[error("tensor error: {0}")]
    Candle(#[from] candle_core::Error),

    /// Model or generation configuration is invalid.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    /// Input tensor has an unexpected shape.
    #[error("invalid tensor shape: expected {expected}, got {actual}")]
    InvalidShape {
        /// Human-readable description of the expected shape.
        expected: String,
        /// Human-readable description of the actual shape.
        actual: String,
    },

    /// Input value or argument violates a precondition.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Convenience result alias for `rustral-model`.
pub type Result<T> = std::result::Result<T, ModelError>;
