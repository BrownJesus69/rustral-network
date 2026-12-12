//! Streaming JSONL indexing, pretrain/SFT datasets, safe SFT label masking,
//! deterministic epoch sampling, and CPU tensor collation for Rustral Network.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod batch;
pub mod dpo;
pub mod error;
pub mod jsonl;
pub mod loader;
pub mod pretrain;
pub mod sampler;
pub mod sft;
pub mod sft_chat;
pub mod stats;

pub use batch::{
    Batch, Collator, DpoBatch, DpoSample, PromptBatch, PromptSample, Sample, TrainBatch,
};
pub use dpo::{DpoConfig, DpoDataset, PromptConfig, PromptDataset};
pub use error::{DataError, Result};
pub use jsonl::JsonlIndex;
pub use loader::{DpoLoader, PretrainLoader, PromptLoader, SftLoader};
pub use pretrain::PretrainDataset;
pub use sampler::EpochSampler;
pub use sft::{
    generate_labels, post_processing_chat, pre_processing_chat, ConversationTurn, SftConfig,
    SftDataset, EMPTY_THINK_TAG, SYSTEM_PROMPTS,
};
pub use stats::{DatasetStats, IGNORE_INDEX};
