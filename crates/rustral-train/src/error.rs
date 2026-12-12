//! Typed error definitions for `rustral-train`.

use thiserror::Error;

/// Errors returned by device resolution, optimization, checkpointing, and training loops.
#[derive(Debug, Error)]
pub enum TrainError {
    /// Underlying tensor or autograd error from `candle-core`.
    #[error("tensor error: {0}")]
    Candle(#[from] candle_core::Error),

    /// Error from `rustral-model`.
    #[error("model error: {0}")]
    Model(#[from] rustral_model::ModelError),

    /// Error from `rustral-data`.
    #[error("data error: {0}")]
    Data(#[from] rustral_data::DataError),

    /// Error from `rustral-tokenizer`.
    #[error("tokenizer error: {0}")]
    Tokenizer(#[from] rustral_tokenizer::TokenizerError),

    /// Filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Invalid training hyperparameter or configuration.
    #[error("invalid training configuration: {0}")]
    InvalidConfig(String),

    /// Requested device is invalid, unavailable, or its feature is not compiled in.
    #[error("unsupported device: {0}")]
    UnsupportedDevice(String),

    /// Requested `(device, dtype)` combination is not supported for training.
    #[error("unsupported dtype {dtype} on device {device}: {reason}")]
    UnsupportedDtype {
        /// Human-readable device identifier.
        device: String,
        /// Human-readable dtype identifier.
        dtype: String,
        /// Reason the combination cannot be used.
        reason: String,
    },

    /// Training aborted after too many consecutive non-finite loss/gradient steps.
    #[error("aborted after {consecutive} consecutive non-finite steps (total skipped: {total})")]
    TooManySkippedSteps {
        /// Consecutive skipped optimizer steps at abort time.
        consecutive: usize,
        /// Total skipped optimizer steps over the run.
        total: usize,
    },

    /// Checkpoint save or resume failure.
    #[error("checkpoint error: {0}")]
    Checkpoint(String),

    /// A mutex protecting training state or `VarMap` was poisoned.
    #[error("internal lock poisoned: {0}")]
    LockPoisoned(&'static str),
}

/// Convenience result alias for `rustral-train`.
pub type Result<T> = std::result::Result<T, TrainError>;
