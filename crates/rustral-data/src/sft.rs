//! SFT conversation dataset with full-sequence label computation and safe truncation.

use std::path::Path;
use std::sync::{Arc, Mutex};

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use rustral_tokenizer::{ChatOptions, RustralTokenizer};

use crate::batch::Sample;
use crate::error::{DataError, Result};
use crate::jsonl::JsonlIndex;
use crate::sampler::mix_seed;
use crate::sft_chat::{convert_turns, parse_conversations};
use crate::stats::{DatasetStats, IGNORE_INDEX};

pub use crate::sft_chat::{
    generate_labels, post_processing_chat, pre_processing_chat, ConversationTurn, EMPTY_THINK_TAG,
    SYSTEM_PROMPTS,
};

/// Configuration for [`SftDataset`].
#[derive(Debug, Clone)]
pub struct SftConfig {
    /// Maximum sequence length after right-truncation.
    pub max_len: usize,
    /// Probability of prepending a random reference system prompt (default `0.2`).
    pub add_system_ratio: f64,
    /// Probability of keeping an empty `<think>\n\n</think>\n\n` block (default `0.2`,
    /// so it is removed with probability `0.8`).
    pub empty_think_ratio: f64,
    /// Deterministic override for empty-think removal (`Some(true)` always removes,
    /// `Some(false)` always keeps, `None` samples using `empty_think_ratio`).
    pub remove_empty_think: Option<bool>,
    /// Base RNG seed for deterministic preprocessing and postprocessing.
    pub seed: u64,
    /// Whether to read/write a `.idx` sidecar cache next to the JSONL file.
    pub use_index_cache: bool,
}

impl SftConfig {
    /// Creates a configuration with reference defaults for a given `max_len`.
    pub fn new(max_len: usize) -> Self {
        Self {
            max_len,
            add_system_ratio: 0.2,
            empty_think_ratio: 0.2,
            remove_empty_think: None,
            seed: 42,
            use_index_cache: false,
        }
    }
}

/// Supervised fine-tuning dataset with full-sequence labelling and no-supervision drop protection.
#[derive(Debug)]
pub struct SftDataset {
    index: JsonlIndex,
    tokenizer: Arc<RustralTokenizer>,
    config: SftConfig,
    assistant_bos_ids: Vec<u32>,
    assistant_eos_ids: Vec<u32>,
    stats: Mutex<DatasetStats>,
}

impl SftDataset {
    /// Opens an SFT JSONL dataset with the given tokenizer and configuration.
    pub fn new(
        path: impl AsRef<Path>,
        tokenizer: Arc<RustralTokenizer>,
        config: SftConfig,
    ) -> Result<Self> {
        if config.max_len == 0 {
            return Err(DataError::InvalidConfig(
                "SftConfig max_len must be at least 1".to_owned(),
            ));
        }
        let index = JsonlIndex::open_with_cache(path, config.use_index_cache)?;
        let assistant_bos_ids =
            tokenizer.encode(&format!("{}assistant\n", tokenizer.bos_token()), false)?;
        let assistant_eos_ids = tokenizer.encode(&format!("{}\n", tokenizer.eos_token()), false)?;
        Ok(Self {
            index,
            tokenizer,
            config,
            assistant_bos_ids,
            assistant_eos_ids,
            stats: Mutex::new(DatasetStats::default()),
        })
    }

    /// Returns the number of indexed records in the JSONL file.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Returns `true` if the dataset contains no records.
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Returns the active [`SftConfig`].
    pub fn config(&self) -> &SftConfig {
        &self.config
    }

    /// Returns the token pattern marking the start of an assistant turn (`<|im_start|>assistant\n`).
    pub fn assistant_bos_ids(&self) -> &[u32] {
        &self.assistant_bos_ids
    }

    /// Returns the token pattern marking the end of an assistant turn (`<|im_end|>\n`).
    pub fn assistant_eos_ids(&self) -> &[u32] {
        &self.assistant_eos_ids
    }

    /// Returns a snapshot of the dataset statistics.
    pub fn stats(&self) -> Result<DatasetStats> {
        self.stats
            .lock()
            .map(|s| s.clone())
            .map_err(|_| DataError::LockPoisoned("SftDataset stats"))
    }

    /// Resets accumulated dataset statistics to zero.
    pub fn reset_stats(&self) -> Result<()> {
        let mut guard = self
            .stats
            .lock()
            .map_err(|_| DataError::LockPoisoned("SftDataset stats"))?;
        *guard = DatasetStats::default();
        Ok(())
    }

    /// Loads and prepares record `index` for epoch 0.
    ///
    /// Returns `Ok(None)` when right-truncation at `max_len` leaves zero
    /// supervised tokens (incrementing `dropped_no_supervision`).
    pub fn get(&self, index: usize) -> Result<Option<Sample>> {
        self.get_for_epoch(index, 0)
    }

    /// Loads and prepares record `index` using a deterministic RNG derived from
    /// `(config.seed, epoch, index)`.
    pub fn get_for_epoch(&self, index: usize, epoch: u64) -> Result<Option<Sample>> {
        let value = match self.index.get(index) {
            Ok(v) => v,
            Err(err) => {
                self.record_malformed()?;
                return Err(err);
            }
        };
        let line = self.index.line_number(index).unwrap_or(index + 1);
        let turns = match parse_conversations(&value, self.index.path(), line) {
            Ok(t) => t,
            Err(err) => {
                self.record_malformed()?;
                return Err(err);
            }
        };

        let mut rng = StdRng::seed_from_u64(mix_seed(self.config.seed, epoch, index as u64));
        self.process_turns(turns, line, &mut rng)
    }

    fn process_turns(
        &self,
        turns: Vec<ConversationTurn>,
        line: usize,
        rng: &mut impl Rng,
    ) -> Result<Option<Sample>> {
        let turns = pre_processing_chat(turns, self.config.add_system_ratio, rng);
        let (messages, tools) = match convert_turns(turns, self.index.path(), line) {
            Ok(pair) => pair,
            Err(err) => {
                self.record_malformed()?;
                return Err(err);
            }
        };

        let rendered = self.tokenizer.apply_chat_template(
            &messages,
            &ChatOptions {
                tools,
                add_generation_prompt: false,
                open_thinking: false,
            },
        )?;
        let prompt = post_processing_chat(
            &rendered,
            self.config.empty_think_ratio,
            self.config.remove_empty_think,
            rng,
        );

        let full_ids = self.tokenizer.encode(&prompt, false)?;
        let full_labels =
            generate_labels(&full_ids, &self.assistant_bos_ids, &self.assistant_eos_ids);

        let max_len = self.config.max_len;
        let was_truncated = full_ids.len() > max_len;
        let kept_len = full_ids.len().min(max_len);

        let mut ids: Vec<i64> = Vec::with_capacity(max_len);
        ids.extend(full_ids[..kept_len].iter().map(|&id| i64::from(id)));
        let mut labels: Vec<i64> = Vec::with_capacity(max_len);
        labels.extend_from_slice(&full_labels[..kept_len]);

        let has_supervision = labels.iter().any(|&l| l != IGNORE_INDEX);
        if !has_supervision {
            let mut stats = self
                .stats
                .lock()
                .map_err(|_| DataError::LockPoisoned("SftDataset stats"))?;
            stats.total_seen += 1;
            stats.dropped_no_supervision += 1;
            return Ok(None);
        }

        ids.resize(max_len, i64::from(self.tokenizer.pad_id()));
        labels.resize(max_len, IGNORE_INDEX);

        {
            let mut stats = self
                .stats
                .lock()
                .map_err(|_| DataError::LockPoisoned("SftDataset stats"))?;
            stats.total_seen += 1;
            stats.emitted += 1;
            if was_truncated {
                stats.truncated += 1;
            }
        }

        Ok(Some(Sample {
            input_ids: ids,
            labels,
        }))
    }

    fn record_malformed(&self) -> Result<()> {
        let mut stats = self
            .stats
            .lock()
            .map_err(|_| DataError::LockPoisoned("SftDataset stats"))?;
        stats.total_seen += 1;
        stats.malformed += 1;
        Ok(())
    }
}
