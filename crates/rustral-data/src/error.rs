//! Error types for `rustral-data`.

use std::path::PathBuf;

use rustral_tokenizer::TokenizerError;

/// Result alias for `rustral-data` operations.
pub type Result<T> = std::result::Result<T, DataError>;

/// Errors produced while indexing, parsing, or collating datasets.
#[derive(Debug, thiserror::Error)]
pub enum DataError {
    /// Filesystem I/O error tied to a specific path.
    #[error("I/O error at {path}: {source}")]
    Io {
        /// Path that failed.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// A line in a JSONL file failed JSON deserialization.
    #[error("malformed JSON in {path} at line {line}: {source}")]
    MalformedJsonLine {
        /// JSONL file path.
        path: PathBuf,
        /// 1-based physical line number.
        line: usize,
        /// Underlying JSON error.
        #[source]
        source: serde_json::Error,
    },

    /// A line in a JSONL file contained invalid UTF-8 bytes.
    #[error("invalid UTF-8 in {path} at line {line}: {source}")]
    InvalidUtf8Line {
        /// JSONL file path.
        path: PathBuf,
        /// 1-based physical line number.
        line: usize,
        /// Underlying UTF-8 error.
        #[source]
        source: std::string::FromUtf8Error,
    },

    /// A parsed JSON line did not conform to the expected dataset schema.
    #[error("malformed record in {path} at line {line}: {message}")]
    MalformedRecord {
        /// JSONL file path.
        path: PathBuf,
        /// 1-based physical line number.
        line: usize,
        /// Explanation of what was invalid or missing.
        message: String,
    },

    /// Requested record index is outside `[0, len)`.
    #[error("record index {index} out of bounds for dataset of length {len}")]
    IndexOutOfBounds {
        /// Requested index.
        index: usize,
        /// Total indexed records.
        len: usize,
    },

    /// Tokenizer error while encoding or rendering a sample.
    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),

    /// Tensor construction error from `candle-core`.
    #[error("tensor error: {0}")]
    Tensor(#[from] candle_core::Error),

    /// Invalid dataset, sampler, or collator configuration.
    #[error("invalid data configuration: {0}")]
    InvalidConfig(String),

    /// Internal mutex was poisoned by a panic on another thread.
    #[error("internal lock poisoned: {0}")]
    LockPoisoned(&'static str),

    /// Attempted to collate an empty slice of samples.
    #[error("cannot collate an empty batch")]
    EmptyBatch,

    /// Samples in a batch had differing sequence lengths during strict collation.
    #[error("mismatched sequence length in batch: expected {expected}, got {actual}")]
    MismatchedSequenceLength {
        /// Expected sequence length from the first sample.
        expected: usize,
        /// Sequence length found in a later sample.
        actual: usize,
    },

    /// A single sample's `input_ids` and `labels` had different lengths.
    #[error("sample input_ids length ({input_len}) does not match labels length ({label_len})")]
    MismatchedSampleFields {
        /// Length of `input_ids`.
        input_len: usize,
        /// Length of `labels`.
        label_len: usize,
    },
}
