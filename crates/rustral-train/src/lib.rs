//! Training engine for Rustral Network (`pretrain`, `sft`, and `lora`).
//!
//! Provides a resumable decoupled [`AdamW`] optimizer, reference cosine LR schedule ([`get_lr`]),
//! explicit device/dtype selection, gradient accumulation and clipping with NaN/inf guards,
//! non-duplicating checkpoint exports, startup run summaries with VRAM-cliff detection, and a
//! single shared [`TrainLoop`] across pretraining, SFT, and LoRA fine-tuning.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod batch_source;
pub mod checkpoint;
pub mod config;
pub mod device;
pub mod error;
pub mod init;
pub mod optim;
pub mod preset;
pub mod summary;
pub mod trainer;

pub use batch_source::{
    BatchSource, EpochBatchIter, FixedBatchSource, PretrainBatchSource, SftBatchSource,
};
pub use checkpoint::{
    default_resume_dir, load_resume_state, load_weights_into_varmap, resolve_output_dirs,
    restore_checkpoint, save_checkpoint, varmap_to_cpu_tensors, ResumeState, SavedCheckpoint,
};
pub use config::{LossHook, ResumeSource, TrainConfig, TrainHooks, TrainReport, TrainState};
pub use device::{resolve_device, resolve_save_dtype, DeviceSpec, ResolvedDevice, TrainDType};
pub use error::{Result, TrainError};
pub use init::reseed_varmap;
pub use optim::{get_lr, AdamW, AdamWConfig, GradAccumulator};
pub use preset::{build_model_config, Preset, PresetDefaults, TrainMode};
pub use summary::{
    compute_param_counts, ParamCounts, RunSummary, StepThroughput, ThroughputMonitor,
};
pub use trainer::TrainLoop;
