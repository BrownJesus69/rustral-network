//! Training presets (`tiny`, `mini`, `small`) and mode defaults (addresses upstream #966).

use std::fmt;
use std::str::FromStr;

use rustral_model::RustralConfig;
use serde::{Deserialize, Serialize};

use crate::error::{Result, TrainError};

/// Training mode supported by `rustral train`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TrainMode {
    /// Causal LM pretraining from scratch (or continuing pretrain) over `{"text": "..."}` JSONL.
    Pretrain,
    /// Full-parameter supervised fine-tuning over conversation JSONL.
    Sft,
    /// Frozen-base Low-Rank Adaptation fine-tuning over conversation JSONL.
    Lora,
    /// Direct Preference Optimization over chosen/rejected conversation pairs.
    Dpo,
    /// White-box knowledge distillation from a frozen teacher model.
    Distill,
    /// Group Relative Policy Optimization (GRPO / CISPO) with rule-based or custom rewards.
    Grpo,
}

impl TrainMode {
    /// Returns the default weight/checkpoint name stem for this mode.
    pub fn default_weight_prefix(self) -> &'static str {
        match self {
            Self::Pretrain => "pretrain",
            Self::Sft => "full_sft",
            Self::Lora => "lora",
            Self::Dpo => "dpo",
            Self::Distill => "full_dist",
            Self::Grpo => "grpo",
        }
    }

    /// Default learning rate when neither preset nor CLI overrides it.
    pub fn default_lr(self) -> f64 {
        match self {
            Self::Pretrain => 5e-4,
            Self::Sft => 1e-5,
            Self::Lora => 1e-4,
            Self::Dpo => 4e-8,
            Self::Distill => 5e-6,
            Self::Grpo => 3e-7,
        }
    }

    /// Default micro-batch size.
    pub fn default_batch_size(self) -> usize {
        match self {
            Self::Pretrain => 32,
            Self::Sft => 16,
            Self::Lora => 32,
            Self::Dpo => 4,
            Self::Distill => 32,
            Self::Grpo => 2,
        }
    }

    /// Default gradient accumulation steps.
    pub fn default_accum_steps(self) -> usize {
        match self {
            Self::Pretrain => 8,
            Self::Sft | Self::Lora | Self::Dpo | Self::Distill | Self::Grpo => 1,
        }
    }

    /// Default epoch count.
    pub fn default_epochs(self) -> u64 {
        match self {
            Self::Pretrain => 2,
            Self::Sft => 2,
            Self::Lora => 10,
            Self::Dpo => 1,
            Self::Distill => 6,
            Self::Grpo => 1,
        }
    }

    /// Default maximum sequence length.
    pub fn default_max_seq_len(self) -> usize {
        match self {
            Self::Pretrain => 340,
            Self::Sft => 768,
            Self::Lora => 340,
            Self::Dpo => 1024,
            Self::Distill => 340,
            Self::Grpo => 768,
        }
    }
}

impl fmt::Display for TrainMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pretrain => write!(f, "pretrain"),
            Self::Sft => write!(f, "sft"),
            Self::Lora => write!(f, "lora"),
            Self::Dpo => write!(f, "dpo"),
            Self::Distill => write!(f, "distill"),
            Self::Grpo => write!(f, "grpo"),
        }
    }
}

/// Named architecture and training hyperparameter presets (`--preset tiny|mini|small`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Preset {
    /// Compact CPU-friendly preset for smoke runs and local iteration (`H=128, L=4`).
    Tiny,
    /// MiniMind-Small reference preset (`H=512, L=8`, ~26M dense params).
    Mini,
    /// MiniMind-Base reference preset (`H=768, L=16`, ~104M dense params).
    Small,
}

/// Concrete default parameters produced by a [`Preset`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PresetDefaults {
    /// Hidden width (`hidden_size`).
    pub hidden_size: usize,
    /// Number of transformer blocks (`num_hidden_layers`).
    pub num_hidden_layers: usize,
    /// Number of query attention heads.
    pub num_attention_heads: usize,
    /// Number of key/value attention heads.
    pub num_key_value_heads: usize,
    /// Default sequence length.
    pub max_seq_len: usize,
    /// Default micro-batch size.
    pub batch_size: usize,
    /// Default gradient accumulation steps.
    pub accum_steps: usize,
    /// Default epochs.
    pub epochs: u64,
    /// Default pretrain learning rate (SFT/LoRA still scale down unless overridden).
    pub lr: f64,
}

impl Preset {
    /// Returns the documented defaults for this preset.
    pub fn defaults(self) -> PresetDefaults {
        match self {
            Self::Tiny => PresetDefaults {
                hidden_size: 128,
                num_hidden_layers: 4,
                num_attention_heads: 4,
                num_key_value_heads: 2,
                max_seq_len: 128,
                batch_size: 8,
                accum_steps: 1,
                epochs: 2,
                lr: 5e-4,
            },
            Self::Mini => PresetDefaults {
                hidden_size: 512,
                num_hidden_layers: 8,
                num_attention_heads: 8,
                num_key_value_heads: 2,
                max_seq_len: 512,
                batch_size: 32,
                accum_steps: 8,
                epochs: 2,
                lr: 5e-4,
            },
            Self::Small => PresetDefaults {
                hidden_size: 768,
                num_hidden_layers: 16,
                num_attention_heads: 8,
                num_key_value_heads: 2,
                max_seq_len: 512,
                batch_size: 16,
                accum_steps: 8,
                epochs: 2,
                lr: 3e-4,
            },
        }
    }

    /// Returns the canonical preset name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tiny => "tiny",
            Self::Mini => "mini",
            Self::Small => "small",
        }
    }
}

impl fmt::Display for Preset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Preset {
    type Err = TrainError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "tiny" => Ok(Self::Tiny),
            "mini" => Ok(Self::Mini),
            "small" => Ok(Self::Small),
            other => Err(TrainError::InvalidConfig(format!(
                "unknown preset '{other}'; expected tiny|mini|small"
            ))),
        }
    }
}

/// Builds a valid [`RustralConfig`] for arbitrary `hidden_size` / `layers` / `use_moe` /
/// `vocab_size`, automatically picking valid GQA head counts when `hidden_size` is small.
pub fn build_model_config(
    hidden_size: usize,
    num_hidden_layers: usize,
    use_moe: bool,
    vocab_size: usize,
    max_seq_len: usize,
    preset: Option<Preset>,
) -> Result<RustralConfig> {
    if hidden_size == 0 || hidden_size % 2 != 0 {
        return Err(TrainError::InvalidConfig(format!(
            "hidden_size must be a positive even integer, got {hidden_size}"
        )));
    }
    let mut cfg = RustralConfig::new(hidden_size, num_hidden_layers, use_moe);
    cfg.vocab_size = vocab_size;
    if max_seq_len > cfg.max_position_embeddings {
        cfg.max_position_embeddings = max_seq_len;
    }

    // Choose valid attention head counts (prefer preset counts when divisible with even head_dim).
    let (desired_heads, desired_kv) = preset
        .map(|p| {
            let d = p.defaults();
            (d.num_attention_heads, d.num_key_value_heads)
        })
        .unwrap_or((8, 4));

    let n_heads = [desired_heads, 8, 4, 2, 1]
        .into_iter()
        .find(|&h| h > 0 && hidden_size % h == 0 && (hidden_size / h) % 2 == 0)
        .ok_or_else(|| {
            TrainError::InvalidConfig(format!(
                "cannot find valid attention head count with even head_dim for hidden_size={hidden_size}"
            ))
        })?;
    let n_kv = [desired_kv, n_heads / 2, 1]
        .into_iter()
        .find(|&kv| kv > 0 && kv <= n_heads && n_heads % kv == 0)
        .unwrap_or(1);

    cfg.num_attention_heads = n_heads;
    cfg.num_key_value_heads = n_kv;
    cfg.head_dim = hidden_size / n_heads;
    cfg.validate()?;
    Ok(cfg)
}
