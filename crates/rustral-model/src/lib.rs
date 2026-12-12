//! Rustral Network causal language model (`rustral-model`).
//!
//! Implements the MiniMind transformer architecture in Rust on top of `candle-core` and
//! `candle-nn`, including RMSNorm, RoPE with YaRN scaling, grouped-query attention with QK norm
//! and KV caching, dense SwiGLU and sorted-dispatch Mixture-of-Experts MLPs, causal LM loss with
//! `ignore_index = -100`, and KV-cached autoregressive generation.

#![deny(missing_docs)]

pub mod attention;
pub mod config;
pub mod error;
pub mod generate;
pub mod hidden;
mod kv_cache;
pub mod lora;
pub mod loss;
mod mask;
pub mod mlp;
pub mod model;
pub mod norm;
pub mod rope;

pub use attention::{repeat_kv, Attention, KvCache};
pub use config::{default_intermediate_size, RopeScaling, RustralConfig};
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
pub use rope::{apply_rotary_pos_emb, precompute_freqs_cis};
