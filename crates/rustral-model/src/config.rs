//! Model configuration types matching the MiniMind JSON schema.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::error::{ModelError, Result};

/// YaRN RoPE scaling parameters for long-context position interpolation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RopeScaling {
    /// High-frequency boundary parameter for the YaRN ramp.
    #[serde(default = "default_beta_fast")]
    pub beta_fast: f64,
    /// Low-frequency boundary parameter for the YaRN ramp.
    #[serde(default = "default_beta_slow")]
    pub beta_slow: f64,
    /// Context length extension factor.
    #[serde(default = "default_factor")]
    pub factor: f64,
    /// Base context length the model was originally trained with.
    #[serde(default = "default_original_max_position_embeddings")]
    pub original_max_position_embeddings: usize,
    /// Multiplicative attention scaling applied to the cos/sin tables.
    #[serde(default = "default_attention_factor")]
    pub attention_factor: f64,
}

impl Default for RopeScaling {
    fn default() -> Self {
        Self {
            beta_fast: default_beta_fast(),
            beta_slow: default_beta_slow(),
            factor: default_factor(),
            original_max_position_embeddings: default_original_max_position_embeddings(),
            attention_factor: default_attention_factor(),
        }
    }
}

/// Configuration for [`crate::RustralModel`].
///
/// Field names match the `fixtures/*/config.json` files and the reference MiniMind config.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(from = "RawRustralConfig")]
pub struct RustralConfig {
    /// Hidden state width (`d_model`).
    pub hidden_size: usize,
    /// Number of transformer decoder blocks.
    pub num_hidden_layers: usize,
    /// Number of query attention heads.
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (grouped-query attention).
    pub num_key_value_heads: usize,
    /// Dimension of each attention head.
    pub head_dim: usize,
    /// SwiGLU feed-forward intermediate width for dense layers.
    pub intermediate_size: usize,
    /// Token vocabulary size.
    pub vocab_size: usize,
    /// Maximum sequence length supported by the precomputed RoPE table.
    pub max_position_embeddings: usize,
    /// Epsilon added inside RMSNorm for numerical stability.
    pub rms_norm_eps: f64,
    /// RoPE base frequency (`theta`).
    pub rope_theta: f64,
    /// Whether `lm_head.weight` shares storage with `model.embed_tokens.weight`.
    pub tie_word_embeddings: bool,
    /// Whether to use Mixture-of-Experts MLP layers instead of dense SwiGLU layers.
    pub use_moe: bool,
    /// Number of routed experts per MoE layer.
    pub num_experts: usize,
    /// Number of top experts selected per token in MoE layers.
    pub num_experts_per_tok: usize,
    /// SwiGLU intermediate width for each MoE expert.
    pub moe_intermediate_size: usize,
    /// Whether to normalize top-k routing probabilities (and use straight-through for k=1).
    pub norm_topk_prob: bool,
    /// Scaling coefficient for the MoE load-balancing auxiliary loss.
    pub router_aux_loss_coef: f64,
    /// Whether YaRN RoPE scaling is enabled at inference time.
    pub inference_rope_scaling: bool,
    /// Optional YaRN RoPE scaling parameters.
    pub rope_scaling: Option<RopeScaling>,
    /// Dropout probability from the reference config.
    ///
    /// Currently unused (all golden fixtures are generated with `dropout = 0.0`).
    pub dropout: f64,
    /// Beginning-of-sequence token ID.
    pub bos_token_id: u32,
    /// End-of-sequence token ID.
    pub eos_token_id: u32,
    /// Hidden activation name (currently `"silu"`).
    pub hidden_act: String,
    /// Flash-attention toggle from the reference config (unused on the CPU backend).
    pub flash_attn: bool,
}

/// Computes the reference default intermediate size: `ceil(hidden_size * pi / 64) * 64`.
pub fn default_intermediate_size(hidden_size: usize) -> usize {
    let blocks = ((hidden_size as f64) * PI / 64.0).ceil() as usize;
    blocks * 64
}

impl RustralConfig {
    /// Creates a config with reference defaults for the given `hidden_size`, `num_hidden_layers`,
    /// and `use_moe` flag.
    pub fn new(hidden_size: usize, num_hidden_layers: usize, use_moe: bool) -> Self {
        let num_attention_heads = 8;
        let intermediate_size = default_intermediate_size(hidden_size);
        Self {
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads: 4,
            head_dim: hidden_size / num_attention_heads,
            intermediate_size,
            vocab_size: 6400,
            max_position_embeddings: 32768,
            rms_norm_eps: 1e-6,
            rope_theta: 1e6,
            tie_word_embeddings: true,
            use_moe,
            num_experts: 4,
            num_experts_per_tok: 1,
            moe_intermediate_size: intermediate_size,
            norm_topk_prob: true,
            router_aux_loss_coef: 5e-4,
            inference_rope_scaling: false,
            rope_scaling: None,
            dropout: 0.0,
            bos_token_id: 1,
            eos_token_id: 2,
            hidden_act: "silu".to_string(),
            flash_attn: true,
        }
    }

    /// Validates all structural invariants before model construction.
    pub fn validate(&self) -> Result<()> {
        let check = |cond: bool, msg: &str| {
            if cond {
                Ok(())
            } else {
                Err(ModelError::InvalidConfig(msg.to_string()))
            }
        };
        check(self.hidden_size > 0, "hidden_size must be > 0")?;
        check(self.num_hidden_layers > 0, "num_hidden_layers must be > 0")?;
        check(self.vocab_size > 0, "vocab_size must be > 0")?;
        check(
            self.num_attention_heads > 0 && self.num_key_value_heads > 0,
            "num_attention_heads and num_key_value_heads must be > 0",
        )?;
        check(
            self.num_attention_heads % self.num_key_value_heads == 0,
            "num_attention_heads must be divisible by num_key_value_heads",
        )?;
        check(
            self.head_dim > 0 && self.head_dim % 2 == 0,
            "head_dim must be a positive even integer",
        )?;
        check(
            self.max_position_embeddings > 0,
            "max_position_embeddings must be > 0",
        )?;
        check(self.intermediate_size > 0, "intermediate_size must be > 0")?;
        check(
            self.hidden_act == "silu",
            "unsupported hidden_act; only 'silu' is supported",
        )?;
        if self.use_moe {
            check(self.num_experts > 0, "num_experts must be > 0 when use_moe")?;
            check(
                self.num_experts_per_tok > 0 && self.num_experts_per_tok <= self.num_experts,
                "num_experts_per_tok must be in 1..=num_experts",
            )?;
            check(
                self.moe_intermediate_size > 0,
                "moe_intermediate_size must be > 0 when use_moe",
            )?;
        }
        if let Some(scaling) = &self.rope_scaling {
            check(
                scaling.factor > 0.0 && scaling.original_max_position_embeddings > 0,
                "rope_scaling factor and original_max_position_embeddings must be positive",
            )?;
        }
        Ok(())
    }
}

impl Default for RustralConfig {
    fn default() -> Self {
        Self::new(768, 8, false)
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct RawRustralConfig {
    hidden_size: Option<usize>,
    num_hidden_layers: Option<usize>,
    num_attention_heads: Option<usize>,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    intermediate_size: Option<usize>,
    vocab_size: Option<usize>,
    max_position_embeddings: Option<usize>,
    rms_norm_eps: Option<f64>,
    rope_theta: Option<f64>,
    tie_word_embeddings: Option<bool>,
    use_moe: Option<bool>,
    num_experts: Option<usize>,
    num_experts_per_tok: Option<usize>,
    moe_intermediate_size: Option<usize>,
    norm_topk_prob: Option<bool>,
    router_aux_loss_coef: Option<f64>,
    inference_rope_scaling: Option<bool>,
    rope_scaling: Option<RopeScaling>,
    dropout: Option<f64>,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    hidden_act: Option<String>,
    flash_attn: Option<bool>,
}

impl From<RawRustralConfig> for RustralConfig {
    fn from(raw: RawRustralConfig) -> Self {
        let hidden_size = raw.hidden_size.unwrap_or(768);
        let num_hidden_layers = raw.num_hidden_layers.unwrap_or(8);
        let use_moe = raw.use_moe.unwrap_or(false);
        let mut cfg = Self::new(hidden_size, num_hidden_layers, use_moe);

        if let Some(v) = raw.num_attention_heads {
            cfg.num_attention_heads = v;
        }
        if let Some(v) = raw.num_key_value_heads {
            cfg.num_key_value_heads = v;
        }
        cfg.head_dim = raw.head_dim.unwrap_or_else(|| {
            cfg.hidden_size
                .checked_div(cfg.num_attention_heads)
                .unwrap_or(0)
        });
        if let Some(v) = raw.intermediate_size {
            cfg.intermediate_size = v;
        }
        cfg.moe_intermediate_size = raw.moe_intermediate_size.unwrap_or(cfg.intermediate_size);
        if let Some(v) = raw.vocab_size {
            cfg.vocab_size = v;
        }
        if let Some(v) = raw.max_position_embeddings {
            cfg.max_position_embeddings = v;
        }
        if let Some(v) = raw.rms_norm_eps {
            cfg.rms_norm_eps = v;
        }
        if let Some(v) = raw.rope_theta {
            cfg.rope_theta = v;
        }
        if let Some(v) = raw.tie_word_embeddings {
            cfg.tie_word_embeddings = v;
        }
        if let Some(v) = raw.num_experts {
            cfg.num_experts = v;
        }
        if let Some(v) = raw.num_experts_per_tok {
            cfg.num_experts_per_tok = v;
        }
        if let Some(v) = raw.norm_topk_prob {
            cfg.norm_topk_prob = v;
        }
        if let Some(v) = raw.router_aux_loss_coef {
            cfg.router_aux_loss_coef = v;
        }
        if let Some(v) = raw.inference_rope_scaling {
            cfg.inference_rope_scaling = v;
        }
        cfg.rope_scaling = raw.rope_scaling.or_else(|| {
            if cfg.inference_rope_scaling {
                Some(RopeScaling::default())
            } else {
                None
            }
        });
        if let Some(v) = raw.dropout {
            cfg.dropout = v;
        }
        if let Some(v) = raw.bos_token_id {
            cfg.bos_token_id = v;
        }
        if let Some(v) = raw.eos_token_id {
            cfg.eos_token_id = v;
        }
        if let Some(v) = raw.hidden_act {
            cfg.hidden_act = v;
        }
        if let Some(v) = raw.flash_attn {
            cfg.flash_attn = v;
        }
        cfg
    }
}

fn default_beta_fast() -> f64 {
    32.0
}
fn default_beta_slow() -> f64 {
    1.0
}
fn default_factor() -> f64 {
    16.0
}
fn default_original_max_position_embeddings() -> usize {
    2048
}
fn default_attention_factor() -> f64 {
    1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_intermediate_size_matches_reference() {
        let cfg_default = RustralConfig::default();
        assert_eq!(cfg_default.hidden_size, 768);
        assert_eq!(cfg_default.intermediate_size, 2432);

        let cfg_64: RustralConfig = serde_json::from_str(r#"{"hidden_size": 64}"#).unwrap();
        assert_eq!(cfg_64.intermediate_size, 256);
        assert_eq!(cfg_64.moe_intermediate_size, 256);
        assert_eq!(default_intermediate_size(768), 2432);
        assert_eq!(default_intermediate_size(64), 256);
    }
}
