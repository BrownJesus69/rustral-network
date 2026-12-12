//! Training engine for Rustral Network (`pretrain`, `sft`, `lora`, `dpo`, `distill`, `grpo`).
//!
//! Provides a resumable decoupled [`AdamW`] optimizer, reference cosine LR schedule ([`get_lr`]),
//! explicit device/dtype selection, gradient accumulation and clipping with NaN/inf guards,
//! non-duplicating checkpoint exports, startup run summaries with VRAM-cliff detection, chunked
//! per-token log-probabilities, rule-based RL rewards, and a single shared [`TrainLoop`] across
//! pretraining, SFT, LoRA, DPO, white-box distillation, and GRPO/CISPO.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod batch_source;
mod causal_lm;
pub mod checkpoint;
pub mod config;
pub mod device;
pub mod distill;
pub mod dpo;
pub mod error;
pub mod grpo;
pub mod init;
pub mod logprob;
pub mod optim;
pub mod posttrain_source;
pub mod preset;
pub mod profiler;
pub mod reward;
pub mod summary;
pub mod trainer;

pub use batch_source::{
    BatchSource, EpochBatchIter, EpochTrainBatchIter, FixedBatchSource, LmBatchSourceAdapter,
    PretrainBatchSource, SftBatchSource, TrainBatchSource,
};
pub use checkpoint::{
    default_resume_dir, load_resume_state, load_weights_into_varmap, resolve_output_dirs,
    restore_checkpoint, save_checkpoint, varmap_to_cpu_tensors, ResumeState, SavedCheckpoint,
};
pub use config::{
    LossHook, ResumeSource, StepLoss, StepObjective, TrainConfig, TrainHooks, TrainReport,
    TrainRuntimeOptions, TrainState,
};
pub use device::{
    log_device_memory, query_device_memory, resolve_device, resolve_save_dtype, DeviceMemoryInfo,
    DeviceSpec, ResolvedDevice, TrainDType,
};
pub use distill::{
    chunked_distillation_loss, run_distill, DistillLossOutput, DistillObjective,
    DistillTrainerConfig,
};
pub use dpo::{
    dpo_loss, dpo_loss_from_seq_logprobs, run_dpo, DpoBatchSource, DpoLossOutput, DpoObjective,
    DpoTrainerConfig, FixedDpoBatchSource,
};
pub use error::{Result, TrainError};
pub use grpo::{
    compute_group_advantages, grpo_policy_loss, k3_kl_penalty, run_grpo, FixedPromptBatchSource,
    GrpoLossType, GrpoObjective, GrpoTrainerConfig, PromptBatchSource, TokenDecoder,
    TokenIdDecoder,
};
pub use init::{build_frozen_model, reseed_varmap};
pub use logprob::{
    token_logprobs, token_logprobs_observed, CountingProjector, LogitsProjector,
    DEFAULT_LOGPROB_CHUNK,
};
pub use optim::{get_lr, AdamW, AdamWConfig, GradAccumulator};
pub use preset::{build_model_config, Preset, PresetDefaults, TrainMode};
pub use profiler::{is_profile_env_enabled, StepPhaseTimings, TrainProfiler};
pub use reward::{
    build_reward_fn, ArithmeticReward, CompositeReward, JsonValidityReward, LengthPenaltyReward,
    RewardFn, ThinkFormatReward,
};
pub use summary::{
    compute_param_counts, ParamCounts, RunSummary, StepThroughput, ThroughputMonitor,
};
pub use trainer::TrainLoop;
