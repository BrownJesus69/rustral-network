//! DPO preference-pair dataset (`DpoDataset`), GRPO prompt dataset (`PromptDataset`), and loaders.

use std::path::Path;
use std::sync::{Arc, Mutex};

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::Value;

use rustral_tokenizer::{ChatOptions, RustralTokenizer};

use crate::batch::{DpoSample, PromptSample};
use crate::error::{DataError, Result};
use crate::jsonl::JsonlIndex;
use crate::sampler::mix_seed;
use crate::sft_chat::{
    convert_turns, generate_labels, post_processing_chat, pre_processing_chat, ConversationTurn,
};
use crate::stats::{DatasetStats, IGNORE_INDEX};

/// Configuration for [`DpoDataset`].
#[derive(Debug, Clone)]
pub struct DpoConfig {
    /// Maximum sequence length before shifting `(x, y, mask)` to length `max_len - 1`.
    pub max_len: usize,
    /// Probability of keeping an empty `<think>\n\n</think>\n\n` block (default `0.2`).
    pub empty_think_ratio: f64,
    /// Deterministic override for empty-think removal (`None` samples per pair).
    pub remove_empty_think: Option<bool>,
    /// Base RNG seed for deterministic preprocessing.
    pub seed: u64,
    /// Whether to read/write a `.idx` sidecar cache next to the JSONL file.
    pub use_index_cache: bool,
}

impl DpoConfig {
    /// Creates a DPO dataset configuration with reference defaults for `max_len`.
    pub fn new(max_len: usize) -> Self {
        Self {
            max_len,
            empty_think_ratio: 0.2,
            remove_empty_think: None,
            seed: 42,
            use_index_cache: false,
        }
    }
}

/// Preference-pair dataset for Direct Preference Optimization (`{"chosen": [...], "rejected": [...]}`).
///
/// Computes response masks on full sequences before truncation and drops pairs where either
/// chosen or rejected has zero supervised tokens inside `max_len` (matching `SftDataset` #887 fix).
#[derive(Debug)]
pub struct DpoDataset {
    index: JsonlIndex,
    tokenizer: Arc<RustralTokenizer>,
    config: DpoConfig,
    assistant_bos_ids: Vec<u32>,
    assistant_eos_ids: Vec<u32>,
    stats: Mutex<DatasetStats>,
}

impl DpoDataset {
    /// Opens a DPO JSONL dataset with the given tokenizer and configuration.
    pub fn new(
        path: impl AsRef<Path>,
        tokenizer: Arc<RustralTokenizer>,
        config: DpoConfig,
    ) -> Result<Self> {
        if config.max_len < 2 {
            return Err(DataError::InvalidConfig(
                "DpoConfig max_len must be at least 2".to_owned(),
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

    /// Returns the active [`DpoConfig`].
    pub fn config(&self) -> &DpoConfig {
        &self.config
    }

    /// Returns a snapshot of accumulated dataset statistics.
    pub fn stats(&self) -> Result<DatasetStats> {
        self.stats
            .lock()
            .map(|s| s.clone())
            .map_err(|_| DataError::LockPoisoned("DpoDataset stats"))
    }

    /// Resets accumulated dataset statistics to zero.
    pub fn reset_stats(&self) -> Result<()> {
        let mut guard = self
            .stats
            .lock()
            .map_err(|_| DataError::LockPoisoned("DpoDataset stats"))?;
        *guard = DatasetStats::default();
        Ok(())
    }

    /// Loads and prepares preference pair `index` for epoch 0.
    pub fn get(&self, index: usize) -> Result<Option<DpoSample>> {
        self.get_for_epoch(index, 0)
    }

    /// Loads and prepares preference pair `index` using RNG derived from `(seed, epoch, index)`.
    ///
    /// Returns `Ok(None)` when truncation leaves zero supervised tokens in chosen or rejected.
    pub fn get_for_epoch(&self, index: usize, epoch: u64) -> Result<Option<DpoSample>> {
        let value = match self.index.get(index) {
            Ok(v) => v,
            Err(err) => {
                self.record_malformed()?;
                return Err(err);
            }
        };
        let line = self.index.line_number(index).unwrap_or(index + 1);
        let chosen_turns = match parse_turn_field(&value, "chosen", self.index.path(), line) {
            Ok(t) => t,
            Err(err) => {
                self.record_malformed()?;
                return Err(err);
            }
        };
        let rejected_turns = match parse_turn_field(&value, "rejected", self.index.path(), line) {
            Ok(t) => t,
            Err(err) => {
                self.record_malformed()?;
                return Err(err);
            }
        };

        let mut rng = StdRng::seed_from_u64(mix_seed(self.config.seed, epoch, index as u64));
        let remove_empty = self
            .config
            .remove_empty_think
            .unwrap_or_else(|| rng.random::<f64>() > self.config.empty_think_ratio);

        let (chosen_ids, chosen_mask, chosen_trunc) =
            self.encode_side(chosen_turns, line, remove_empty, &mut rng)?;
        let (rejected_ids, rejected_mask, rejected_trunc) =
            self.encode_side(rejected_turns, line, remove_empty, &mut rng)?;

        let chosen_has_sup = chosen_mask[1..].contains(&1);
        let rejected_has_sup = rejected_mask[1..].contains(&1);
        if !chosen_has_sup || !rejected_has_sup {
            let mut stats = self
                .stats
                .lock()
                .map_err(|_| DataError::LockPoisoned("DpoDataset stats"))?;
            stats.total_seen += 1;
            stats.dropped_no_supervision += 1;
            return Ok(None);
        }

        {
            let mut stats = self
                .stats
                .lock()
                .map_err(|_| DataError::LockPoisoned("DpoDataset stats"))?;
            stats.total_seen += 1;
            stats.emitted += 1;
            if chosen_trunc || rejected_trunc {
                stats.truncated += 1;
            }
        }

        let seq_len = self.config.max_len;
        Ok(Some(DpoSample {
            x_chosen: chosen_ids[..seq_len - 1].to_vec(),
            y_chosen: chosen_ids[1..seq_len].to_vec(),
            mask_chosen: chosen_mask[1..seq_len].to_vec(),
            x_rejected: rejected_ids[..seq_len - 1].to_vec(),
            y_rejected: rejected_ids[1..seq_len].to_vec(),
            mask_rejected: rejected_mask[1..seq_len].to_vec(),
        }))
    }

    fn encode_side(
        &self,
        turns: Vec<ConversationTurn>,
        line: usize,
        remove_empty: bool,
        rng: &mut impl Rng,
    ) -> Result<(Vec<i64>, Vec<u8>, bool)> {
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
            Some(remove_empty),
            rng,
        );
        let full_ids = self.tokenizer.encode(&prompt, false)?;
        let full_labels =
            generate_labels(&full_ids, &self.assistant_bos_ids, &self.assistant_eos_ids);

        let max_len = self.config.max_len;
        let was_truncated = full_ids.len() > max_len;
        let kept = full_ids.len().min(max_len);

        let mut ids = Vec::with_capacity(max_len);
        ids.extend(full_ids[..kept].iter().map(|&id| i64::from(id)));
        ids.resize(max_len, i64::from(self.tokenizer.pad_id()));

        let mut mask = Vec::with_capacity(max_len);
        mask.extend(
            full_labels[..kept]
                .iter()
                .map(|&l| u8::from(l != IGNORE_INDEX)),
        );
        mask.resize(max_len, 0);

        Ok((ids, mask, was_truncated))
    }

    fn record_malformed(&self) -> Result<()> {
        let mut stats = self
            .stats
            .lock()
            .map_err(|_| DataError::LockPoisoned("DpoDataset stats"))?;
        stats.total_seen += 1;
        stats.malformed += 1;
        Ok(())
    }
}

/// Configuration for [`PromptDataset`] used by GRPO/CISPO rollouts.
#[derive(Debug, Clone)]
pub struct PromptConfig {
    /// Maximum prompt token length (keeps the trailing `max_prompt_len` tokens when longer).
    pub max_prompt_len: usize,
    /// Probability of opening `<think>` when rendering conversation prompts.
    pub thinking_ratio: f64,
    /// Probability of prepending a random reference system prompt to conversation prompts.
    pub add_system_ratio: f64,
    /// Base RNG seed.
    pub seed: u64,
    /// Whether to read/write a `.idx` sidecar cache.
    pub use_index_cache: bool,
}

impl PromptConfig {
    /// Creates a prompt dataset configuration with sensible defaults.
    pub fn new(max_prompt_len: usize) -> Self {
        Self {
            max_prompt_len,
            thinking_ratio: 0.0,
            add_system_ratio: 0.0,
            seed: 42,
            use_index_cache: false,
        }
    }
}

/// Prompt-only dataset for RL/GRPO rollouts supporting `{"prompt": "..."}` or `{"conversations": [...]}`.
#[derive(Debug)]
pub struct PromptDataset {
    index: JsonlIndex,
    tokenizer: Arc<RustralTokenizer>,
    config: PromptConfig,
}

impl PromptDataset {
    /// Opens a JSONL prompt dataset.
    pub fn new(
        path: impl AsRef<Path>,
        tokenizer: Arc<RustralTokenizer>,
        config: PromptConfig,
    ) -> Result<Self> {
        if config.max_prompt_len == 0 {
            return Err(DataError::InvalidConfig(
                "PromptConfig max_prompt_len must be >= 1".to_owned(),
            ));
        }
        let index = JsonlIndex::open_with_cache(path, config.use_index_cache)?;
        Ok(Self {
            index,
            tokenizer,
            config,
        })
    }

    /// Returns the number of indexed prompt records.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Returns `true` if the dataset is empty.
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Returns the active [`PromptConfig`].
    pub fn config(&self) -> &PromptConfig {
        &self.config
    }

    /// Loads and tokenizes prompt `index` for `epoch`.
    pub fn get_for_epoch(&self, index: usize, epoch: u64) -> Result<PromptSample> {
        let value = self.index.get(index)?;
        let line = self.index.line_number(index).unwrap_or(index + 1);
        let mut rng = StdRng::seed_from_u64(mix_seed(self.config.seed, epoch, index as u64));

        let prompt_text = if let Some(prompt_str) = value.get("prompt").and_then(Value::as_str) {
            prompt_str.to_owned()
        } else {
            let mut turns = parse_turn_field(&value, "conversations", self.index.path(), line)?;
            if turns.last().is_some_and(|t| t.role == "assistant") && turns.len() > 1 {
                turns.pop();
            }
            let turns = pre_processing_chat(turns, self.config.add_system_ratio, &mut rng);
            let (messages, tools) = convert_turns(turns, self.index.path(), line)?;
            let open_thinking = rng.random::<f64>() < self.config.thinking_ratio;
            self.tokenizer.apply_chat_template(
                &messages,
                &ChatOptions {
                    tools,
                    add_generation_prompt: true,
                    open_thinking,
                },
            )?
        };

        let mut token_ids = self.tokenizer.encode(&prompt_text, false)?;
        if token_ids.is_empty() {
            token_ids.push(self.tokenizer.bos_id());
        }
        if token_ids.len() > self.config.max_prompt_len {
            let start = token_ids.len() - self.config.max_prompt_len;
            token_ids = token_ids[start..].to_vec();
        }
        Ok(PromptSample {
            prompt_text,
            prompt_ids: token_ids,
        })
    }
}

fn parse_turn_field(
    value: &Value,
    field: &str,
    path: &Path,
    line: usize,
) -> Result<Vec<ConversationTurn>> {
    let arr = value.get(field).ok_or_else(|| DataError::MalformedRecord {
        path: path.to_path_buf(),
        line,
        message: format!("missing '{field}' field"),
    })?;
    serde_json::from_value(arr.clone()).map_err(|err| DataError::MalformedRecord {
        path: path.to_path_buf(),
        line,
        message: format!("invalid '{field}' array: {err}"),
    })
}
