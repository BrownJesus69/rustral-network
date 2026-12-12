//! Dataset statistics and shared label constants.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Label value ignored by cross-entropy loss (`-100`, matching PyTorch).
pub const IGNORE_INDEX: i64 = -100;

/// Cumulative counters tracking dataset health and truncation outcomes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetStats {
    /// Total samples inspected from the underlying JSONL file.
    pub total_seen: usize,
    /// Samples emitted with valid supervision.
    pub emitted: usize,
    /// Emitted samples whose token sequence was right-truncated at `max_len`.
    pub truncated: usize,
    /// SFT samples dropped because no supervised token remained inside `max_len`.
    pub dropped_no_supervision: usize,
    /// Samples that failed JSON parsing or schema validation.
    pub malformed: usize,
}

impl fmt::Display for DatasetStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "total_seen={}, emitted={}, truncated={}, dropped_no_supervision={}, malformed={}",
            self.total_seen,
            self.emitted,
            self.truncated,
            self.dropped_no_supervision,
            self.malformed
        )
    }
}
