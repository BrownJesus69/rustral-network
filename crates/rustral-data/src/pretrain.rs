//! Pretraining JSONL dataset (`{"text": "..."}`).

use std::path::Path;
use std::sync::{Arc, Mutex};

use serde_json::Value;

use rustral_tokenizer::RustralTokenizer;

use crate::batch::Sample;
use crate::error::{DataError, Result};
use crate::jsonl::JsonlIndex;
use crate::stats::{DatasetStats, IGNORE_INDEX};

/// Pretraining dataset yielding `[bos, tokens..., eos, pad...]` samples with
/// `-100` labels on padding positions.
#[derive(Debug)]
pub struct PretrainDataset {
    index: JsonlIndex,
    tokenizer: Arc<RustralTokenizer>,
    max_len: usize,
    stats: Mutex<DatasetStats>,
}

impl PretrainDataset {
    /// Opens a pretraining JSONL dataset without writing a `.idx` cache.
    pub fn new(
        path: impl AsRef<Path>,
        tokenizer: Arc<RustralTokenizer>,
        max_len: usize,
    ) -> Result<Self> {
        Self::with_cache(path, tokenizer, max_len, false)
    }

    /// Opens a pretraining JSONL dataset with optional `.idx` sidecar caching.
    pub fn with_cache(
        path: impl AsRef<Path>,
        tokenizer: Arc<RustralTokenizer>,
        max_len: usize,
        use_cache: bool,
    ) -> Result<Self> {
        if max_len < 2 {
            return Err(DataError::InvalidConfig(
                "PretrainDataset max_len must be at least 2 (for BOS and EOS)".to_owned(),
            ));
        }
        let index = JsonlIndex::open_with_cache(path, use_cache)?;
        Ok(Self {
            index,
            tokenizer,
            max_len,
            stats: Mutex::new(DatasetStats::default()),
        })
    }

    /// Returns the number of indexed samples in the JSONL file.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Returns `true` if the dataset has no samples.
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Returns the fixed output sequence length.
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// Returns a snapshot of the dataset statistics.
    pub fn stats(&self) -> Result<DatasetStats> {
        self.stats
            .lock()
            .map(|s| s.clone())
            .map_err(|_| DataError::LockPoisoned("PretrainDataset stats"))
    }

    /// Resets accumulated dataset statistics to zero.
    pub fn reset_stats(&self) -> Result<()> {
        let mut guard = self
            .stats
            .lock()
            .map_err(|_| DataError::LockPoisoned("PretrainDataset stats"))?;
        *guard = DatasetStats::default();
        Ok(())
    }

    /// Loads, tokenizes, and pads sample `index`.
    pub fn get(&self, index: usize) -> Result<Sample> {
        let value = match self.index.get(index) {
            Ok(v) => v,
            Err(err) => {
                self.record_malformed()?;
                return Err(err);
            }
        };
        let line = self.index.line_number(index).unwrap_or(index + 1);
        let text = match extract_text(&value) {
            Some(t) => t,
            None => {
                self.record_malformed()?;
                return Err(DataError::MalformedRecord {
                    path: self.index.path().to_path_buf(),
                    line,
                    message: "missing or null 'text' field".to_owned(),
                });
            }
        };

        let raw_tokens = self.tokenizer.encode(&text, false)?;
        let max_body = self.max_len - 2;
        let was_truncated = raw_tokens.len() > max_body;

        let bos_id = self.tokenizer.bos_id();
        let eos_id = self.tokenizer.eos_id();
        let pad_id = self.tokenizer.pad_id();

        let mut ids = Vec::with_capacity(self.max_len);
        ids.push(i64::from(bos_id));
        for &tok in raw_tokens.iter().take(max_body) {
            ids.push(i64::from(tok));
        }
        ids.push(i64::from(eos_id));
        ids.resize(self.max_len, i64::from(pad_id));

        let pad_i64 = i64::from(pad_id);
        let labels: Vec<i64> = ids
            .iter()
            .map(|&id| if id == pad_i64 { IGNORE_INDEX } else { id })
            .collect();

        {
            let mut stats = self
                .stats
                .lock()
                .map_err(|_| DataError::LockPoisoned("PretrainDataset stats"))?;
            stats.total_seen += 1;
            stats.emitted += 1;
            if was_truncated {
                stats.truncated += 1;
            }
        }

        Ok(Sample {
            input_ids: ids,
            labels,
        })
    }

    fn record_malformed(&self) -> Result<()> {
        let mut stats = self
            .stats
            .lock()
            .map_err(|_| DataError::LockPoisoned("PretrainDataset stats"))?;
        stats.total_seen += 1;
        stats.malformed += 1;
        Ok(())
    }
}

fn extract_text(value: &Value) -> Option<String> {
    let field = value.get("text")?;
    match field {
        Value::String(s) => Some(s.clone()),
        Value::Null => None,
        other => Some(other.to_string()),
    }
}
