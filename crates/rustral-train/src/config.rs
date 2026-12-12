//! Configuration, hooks, and report types for [`crate::TrainLoop`].

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use candle_core::Tensor;
use candle_nn::VarMap;
use rustral_model::{LoraConfig, RustralConfig, RustralModel};

use crate::device::{DeviceSpec, TrainDType};
use crate::error::{Result, TrainError};
use crate::optim::AdamW;
use crate::preset::{Preset, TrainMode};

/// Where `--resume` should look for an existing checkpoint directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResumeSource {
    /// Look up `<checkpoints_dir>/<run_name>_resume/`; warn and start fresh if absent.
    Auto,
    /// Require an explicit resume directory path.
    Path(PathBuf),
}

/// Complete configuration for [`crate::TrainLoop::run`].
#[derive(Debug, Clone)]
pub struct TrainConfig {
    /// Training mode (`pretrain`, `sft`, `lora`).
    pub mode: TrainMode,
    /// Optional preset used to derive defaults (logged in startup table).
    pub preset: Option<Preset>,
    /// Model architecture configuration.
    pub model_config: RustralConfig,
    /// LoRA adapter hyperparameters (required when `mode == TrainMode::Lora`).
    pub lora_config: Option<LoraConfig>,
    /// Output root directory (`<out_dir>/out/` and `<out_dir>/checkpoints/`).
    pub out_dir: PathBuf,
    /// Optional explicit override for the `checkpoints/` directory.
    pub checkpoints_dir: Option<PathBuf>,
    /// Run weight/checkpoint stem (e.g. `pretrain_128`).
    pub run_name: String,
    /// Optional initial weights file (`.safetensors`) to initialize base weights from.
    pub from_weight: Option<PathBuf>,
    /// Optional resume specification.
    pub resume: Option<ResumeSource>,
    /// Requested compute device.
    pub device: DeviceSpec,
    /// Training compute dtype.
    pub dtype: TrainDType,
    /// Inference export dtype (`out/<name>.safetensors`, default `f16`).
    pub save_dtype: TrainDType,
    /// Number of training epochs.
    pub epochs: u64,
    /// Optional total optimizer step cap (defines LR schedule horizon when set).
    pub max_steps: Option<usize>,
    /// Optional limit on optimizer steps executed during this invocation (without changing total
    /// schedule steps, useful for split/resume tests).
    pub stop_after_steps: Option<usize>,
    /// Micro-batch size.
    pub batch_size: usize,
    /// Gradient accumulation micro-steps per optimizer step.
    pub accum_steps: usize,
    /// Peak learning rate.
    pub lr: f64,
    /// Linear warmup ratio of total optimizer steps.
    pub warmup_ratio: f64,
    /// Decoupled AdamW weight decay.
    pub weight_decay: f64,
    /// Global L2 gradient clipping threshold (`<= 0` disables clipping).
    pub grad_clip: f64,
    /// Maximum consecutive non-finite skipped steps before aborting (default `20`).
    pub max_consecutive_skips: usize,
    /// Deterministic RNG seed.
    pub seed: u64,
    /// Logging cadence in optimizer steps.
    pub log_interval: usize,
    /// Checkpoint saving cadence in optimizer steps.
    pub save_interval: usize,
    /// Maximum sequence length.
    pub max_seq_len: usize,
    /// Whether to write checkpoints to disk during/at the end of training.
    pub enable_checkpointing: bool,
}

impl TrainConfig {
    /// Validates configuration invariants before starting training.
    pub fn validate(&self) -> Result<()> {
        self.model_config.validate()?;
        if self.epochs == 0 {
            return Err(TrainError::InvalidConfig("epochs must be >= 1".into()));
        }
        if self.batch_size == 0 {
            return Err(TrainError::InvalidConfig("batch_size must be >= 1".into()));
        }
        if self.accum_steps == 0 {
            return Err(TrainError::InvalidConfig("accum_steps must be >= 1".into()));
        }
        if self.max_consecutive_skips == 0 {
            return Err(TrainError::InvalidConfig(
                "max_consecutive_skips must be >= 1".into(),
            ));
        }
        if self.log_interval == 0 {
            return Err(TrainError::InvalidConfig(
                "log_interval must be >= 1".into(),
            ));
        }
        if self.save_interval == 0 {
            return Err(TrainError::InvalidConfig(
                "save_interval must be >= 1".into(),
            ));
        }
        if self.mode == TrainMode::Lora {
            let lora_cfg = self.lora_config.as_ref().ok_or_else(|| {
                TrainError::InvalidConfig("lora_config is required for TrainMode::Lora".into())
            })?;
            lora_cfg.validate()?;
        }
        Ok(())
    }
}

/// Optional callback transforming each micro-batch loss tensor (e.g. for NaN injection tests).
pub type LossHook = Box<dyn FnMut(usize, Tensor) -> Result<Tensor>>;

/// Runtime hooks passed into [`crate::TrainLoop::run`].
#[derive(Default)]
pub struct TrainHooks {
    /// Cooperative cancellation flag (set by Ctrl-C handler to save a clean checkpoint and exit).
    pub cancel: Option<Arc<AtomicBool>>,
    /// Optional micro-step loss hook `(next_opt_step, loss_tensor) -> loss_tensor`.
    pub loss_hook: Option<LossHook>,
}

/// Summary returned by [`crate::TrainLoop::run`] upon completion or clean interruption.
#[derive(Debug, Clone)]
pub struct TrainReport {
    /// Final optimizer step index reached.
    pub final_step: usize,
    /// Number of epochs completed to exhaustion.
    pub epochs_completed: u64,
    /// First finite step loss observed.
    pub initial_loss: Option<f32>,
    /// Last finite step loss observed.
    pub final_loss: Option<f32>,
    /// Per-step average losses recorded (finite and non-finite).
    pub loss_history: Vec<f32>,
    /// Total optimizer steps skipped by the NaN/inf guard.
    pub skipped_steps: usize,
    /// Consecutive skipped steps at exit.
    pub consecutive_skipped_steps: usize,
    /// `true` if training stopped early due to cancellation (Ctrl-C).
    pub interrupted: bool,
    /// Path of the most recent inference weights export.
    pub last_weights_path: Option<PathBuf>,
    /// Path of the most recent resume checkpoint directory.
    pub last_resume_dir: Option<PathBuf>,
}

/// Holds a live model, its trainable `VarMap`, and its `AdamW` optimizer.
pub struct TrainState {
    /// Active causal language model.
    pub model: RustralModel,
    /// Trainable parameters (`all` for pretrain/SFT, `LoRA A/B` only for LoRA).
    pub trainable_varmap: VarMap,
    /// Active optimizer over `trainable_varmap`.
    pub optimizer: AdamW,
}
