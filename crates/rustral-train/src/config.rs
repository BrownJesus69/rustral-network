//! Configuration, hooks, and report types for [`crate::TrainLoop`].

use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use candle_core::{DType, Device, Tensor};
use candle_nn::VarMap;
use rustral_data::TrainBatch;
use rustral_model::{LoraConfig, RustralConfig, RustralModel};
use serde::{Deserialize, Serialize};

use crate::device::{DeviceSpec, TrainDType};
use crate::error::{Result, TrainError};
use crate::logprob::DEFAULT_LOGPROB_CHUNK;
use crate::optim::AdamW;
use crate::preset::{Preset, TrainMode};
use crate::profiler::{StepPhaseTimings, TrainProfiler};

/// Optional runtime efficiency and profiling controls passed to [`crate::TrainLoop::run_with_options`].
#[derive(Debug, Clone)]
pub struct TrainRuntimeOptions {
    /// Enables synchronized per-phase and single-step per-op profiling (`--profile` / `RUSTRAL_PROFILE=1`).
    pub profile: bool,
    /// Master parameter storage dtype for trainable `Var`s (default `F32` for true mixed precision
    /// when `TrainConfig::dtype` is `Bf16` or `F16`).
    pub param_dtype: TrainDType,
    /// Query chunk size for memory-lean attention (`0` disables chunking).
    pub attn_chunk_size: usize,
}

impl Default for TrainRuntimeOptions {
    fn default() -> Self {
        Self {
            profile: false,
            param_dtype: TrainDType::F32,
            attn_chunk_size: 128,
        }
    }
}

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

/// Output of one micro-batch forward and objective evaluation inside [`crate::TrainLoop`].
pub struct StepLoss {
    /// Differentiable scalar loss tensor to backpropagate.
    pub loss: Tensor,
    /// Auxiliary MoE router loss value for logging (`0.0` when dense or disabled).
    pub aux_loss: f32,
    /// Number of tokens processed in this micro-batch (for throughput tracking).
    pub num_tokens: usize,
    /// Optional objective-specific scalar metrics logged alongside the main loss.
    pub metrics: Vec<(&'static str, f32)>,
}

/// Pluggable micro-batch training objective driven by [`crate::TrainLoop`].
///
/// Pretrain, SFT, LoRA, DPO, white-box distillation, and GRPO/CISPO all execute through this trait
/// so gradient accumulation, global-norm clipping, NaN/inf step skipping, LR scheduling, and
/// checkpointing live in a single code path (structural fix for upstream #853).
pub trait StepObjective {
    /// Backpropagates a scaled micro-batch loss; objectives may recompute activations.
    fn backward(&mut self, loss: &Tensor) -> Result<candle_core::backprop::GradStore> {
        Ok(loss.backward()?)
    }

    /// Called once after `TrainLoop` builds or restores the trainable model and resolves device/dtype.
    fn on_init(
        &mut self,
        _model: &RustralModel,
        _varmap: &VarMap,
        _dtype: DType,
        _device: &Device,
    ) -> Result<()> {
        Ok(())
    }

    /// Computes the micro-batch loss for `batch` using `model` on `device`.
    fn compute_loss(
        &mut self,
        model: &RustralModel,
        batch: &TrainBatch,
        device: &Device,
        next_step: usize,
    ) -> Result<StepLoss>;

    /// Profiled variant of [`Self::compute_loss`] that records phase timings (`h2d`, `forward`,
    /// `loss`) when `profiler.is_enabled()` is `true`.
    #[allow(clippy::too_many_arguments)]
    fn compute_loss_profiled(
        &mut self,
        model: &RustralModel,
        batch: &TrainBatch,
        device: &Device,
        next_step: usize,
        _total_steps: usize,
        profiler: &mut TrainProfiler,
        timings: &mut StepPhaseTimings,
    ) -> Result<StepLoss> {
        profiler.sync(device)?;
        let t = profiler.start();
        let out = self.compute_loss(model, batch, device, next_step)?;
        timings.forward_ms += profiler.finish(t, device)?;
        Ok(out)
    }

    /// Optional callback invoked after a finite optimizer step finishes.
    fn on_optimizer_step(&mut self, _model: &RustralModel, _step: usize) -> Result<()> {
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

/// Policy optimization objective variant (`--loss-type grpo|cispo`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GrpoLossType {
    /// Standard PPO/GRPO clipped surrogate objective.
    #[default]
    Grpo,
    /// CISPO: clamps detached importance weight `<= epsilon_high` and keeps gradient on all tokens.
    Cispo,
}

impl fmt::Display for GrpoLossType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Grpo => write!(f, "grpo"),
            Self::Cispo => write!(f, "cispo"),
        }
    }
}

impl FromStr for GrpoLossType {
    type Err = TrainError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "grpo" => Ok(Self::Grpo),
            "cispo" => Ok(Self::Cispo),
            other => Err(TrainError::InvalidConfig(format!(
                "unknown loss-type '{other}'; expected grpo|cispo"
            ))),
        }
    }
}

/// Hyperparameters for GRPO / CISPO rollout and policy optimization.
#[derive(Debug, Clone)]
pub struct GrpoTrainerConfig {
    /// Loss variant (`grpo` or `cispo`).
    pub loss_type: GrpoLossType,
    /// Number of sampled completions per prompt (`G`).
    pub num_generations: usize,
    /// Maximum newly generated tokens per rollout.
    pub max_gen_len: usize,
    /// Sampling temperature during rollouts.
    pub temperature: f64,
    /// Top-k sampling cap (`0` disables).
    pub top_k: usize,
    /// Nucleus sampling threshold in `(0.0, 1.0]`.
    pub top_p: f64,
    /// KL penalty coefficient against the frozen reference policy (`beta`, default `0.1`).
    pub beta: f64,
    /// PPO/GRPO clip epsilon (`1 - eps .. 1 + eps`, default `0.2`).
    pub epsilon: f64,
    /// CISPO upper clamp for the detached importance ratio (default `5.0`).
    pub epsilon_high: f64,
    /// Sequence chunk size for chunked [`crate::token_logprobs`] (default `256`).
    pub chunk_size: usize,
    /// Optional EOS token ID used to stop generation and mask post-EOS tokens.
    pub eos_token_id: Option<u32>,
    /// Padding token ID used when batching variable-length rollouts.
    pub pad_token_id: u32,
    /// Optional explicit reference model weights path (defaults to policy init / `from_weight`).
    pub ref_weight: Option<PathBuf>,
    /// Base seed for deterministic rollout sampling.
    pub seed: u64,
}

impl Default for GrpoTrainerConfig {
    fn default() -> Self {
        Self {
            loss_type: GrpoLossType::Grpo,
            num_generations: 4,
            max_gen_len: 64,
            temperature: 0.8,
            top_k: 50,
            top_p: 0.95,
            beta: 0.1,
            epsilon: 0.2,
            epsilon_high: 5.0,
            chunk_size: DEFAULT_LOGPROB_CHUNK,
            eos_token_id: Some(2),
            pad_token_id: 0,
            ref_weight: None,
            seed: 42,
        }
    }
}

impl GrpoTrainerConfig {
    /// Validates GRPO/CISPO hyperparameters.
    pub fn validate(&self) -> Result<()> {
        if self.num_generations == 0 {
            return Err(TrainError::InvalidConfig(
                "num_generations must be >= 1".into(),
            ));
        }
        if self.max_gen_len == 0 {
            return Err(TrainError::InvalidConfig("max_gen_len must be >= 1".into()));
        }
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return Err(TrainError::InvalidConfig(
                "temperature must be finite and > 0".into(),
            ));
        }
        if !self.beta.is_finite() || self.beta < 0.0 {
            return Err(TrainError::InvalidConfig(
                "beta must be finite and >= 0".into(),
            ));
        }
        if !self.epsilon.is_finite() || self.epsilon <= 0.0 {
            return Err(TrainError::InvalidConfig(
                "epsilon must be finite and > 0".into(),
            ));
        }
        if !self.epsilon_high.is_finite() || self.epsilon_high <= 0.0 {
            return Err(TrainError::InvalidConfig(
                "epsilon_high must be finite and > 0".into(),
            ));
        }
        if self.chunk_size == 0 {
            return Err(TrainError::InvalidConfig("chunk_size must be >= 1".into()));
        }
        Ok(())
    }
}
