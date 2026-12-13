//! Rustral Network causal language model (`rustral-model`).
//!
//! Implements a transformer inspired by MiniMind, retaining reference architecture compatibility,
//! on top of `candle-core` and `candle-nn`, including RMSNorm, RoPE with YaRN scaling,
//! grouped-query attention with QK norm
//! and KV caching, dense SwiGLU and sorted-dispatch Mixture-of-Experts MLPs, causal LM loss with
//! `ignore_index = -100`, and KV-cached autoregressive generation.

#![deny(missing_docs)]

pub mod activation_checkpoint;
pub mod attention;
mod chunked_attn;
pub mod config;
pub mod convert;
pub mod error;
pub mod fused;
pub mod generate;
pub mod hidden;
mod kv_cache;
pub mod lora;
pub mod loss;
mod mask;
mod mixed;
pub mod mlp;
pub mod model;
pub mod norm;
pub mod profile;
pub mod rope;

pub use attention::{repeat_kv, Attention, KvCache};
pub use config::{default_intermediate_size, RopeScaling, RustralConfig};
pub use convert::{
    convert_hf_to_safetensors, convert_pth_to_safetensors, convert_safetensors, load_hf_state_dict,
    load_pth_state_dict, load_safetensors_state_dict, normalize_state_dict,
    save_safetensors_atomic, ConvertOptions, ConvertReport,
};
pub use error::{ModelError, Result};
pub use generate::{generate, GenerationConfig};
pub use hidden::HiddenOutput;
pub use lora::{
    apply_lora, load_lora, merge_lora, merge_lora_files, save_lora, LoraAdapter, LoraConfig,
    LoraLinear,
};
pub use loss::{causal_lm_loss, IGNORE_INDEX};
pub use mlp::{FeedForward, Mlp, MoeFeedForward};
pub use model::{ModelOutput, RustralModel};
pub use norm::RmsNorm;
pub use profile::LayerBreakdown;
pub use rope::{apply_rotary_pos_emb, precompute_freqs_cis};
