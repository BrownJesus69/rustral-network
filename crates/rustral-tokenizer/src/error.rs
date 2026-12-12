//! Error types for `rustral-tokenizer`.

use std::path::PathBuf;

/// Result alias for `rustral-tokenizer` operations.
pub type Result<T> = std::result::Result<T, TokenizerError>;

/// Errors produced while loading, running, or training a tokenizer.
#[derive(Debug, thiserror::Error)]
pub enum TokenizerError {
    /// Filesystem I/O failure tied to a specific path.
    #[error("I/O error at {path}: {source}")]
    Io {
        /// Path that caused the failure.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// JSON parsing or serialization failure.
    #[error("JSON error ({context}): {source}")]
    Json {
        /// Description of what was being parsed or serialized.
        context: String,
        /// Underlying `serde_json` error.
        #[source]
        source: serde_json::Error,
    },

    /// Error returned by the underlying `tokenizers` backend.
    #[error("tokenizer backend error: {0}")]
    Backend(String),

    /// A required special token (BOS/EOS/PAD) is absent from the vocabulary.
    #[error("configured {role} token '{token}' not found in tokenizer vocabulary")]
    MissingSpecialToken {
        /// Logical role (`"bos"`, `"eos"`, or `"pad"`).
        role: &'static str,
        /// Literal token string that was looked up.
        token: String,
    },

    /// Chat template compilation or rendering failure.
    #[error("chat template error: {0}")]
    Template(String),

    /// Invalid configuration or training arguments.
    #[error("invalid tokenizer configuration: {0}")]
    InvalidConfig(String),

    /// Corpus line failed JSON parsing during BPE training.
    #[error("malformed JSONL in {path} at line {line}: {source}")]
    MalformedCorpusLine {
        /// Corpus file path.
        path: PathBuf,
        /// 1-based line number.
        line: usize,
        /// Underlying JSON error.
        #[source]
        source: serde_json::Error,
    },

    /// No non-empty training texts were found in the supplied corpus files.
    #[error("training corpus produced no non-empty text samples")]
    EmptyCorpus,
}

impl TokenizerError {
    /// Convenience constructor for [`TokenizerError::Backend`].
    pub(crate) fn backend(err: impl std::fmt::Display) -> Self {
        Self::Backend(err.to_string())
    }
}
