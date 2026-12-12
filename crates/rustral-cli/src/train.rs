//! Training and LoRA merge subcommands (`rustral train ...`, `rustral lora merge`).

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use rustral_data::{PretrainDataset, SftConfig, SftDataset};
use rustral_model::{merge_lora_files, LoraConfig};
use rustral_train::{
    build_model_config, DeviceSpec, Preset, PretrainBatchSource, ResumeSource, SftBatchSource,
    TrainConfig, TrainDType, TrainHooks, TrainLoop, TrainMode, TrainRuntimeOptions,
};
use tracing::info;

use crate::posttrain::{
    run_distill_cmd, run_dpo_cmd, run_grpo_cmd, DistillTrainArgs, DpoTrainArgs, GrpoTrainArgs,
};
use crate::{install_cancel_handler, load_tokenizer};

#[derive(Debug, Subcommand)]
pub(crate) enum TrainSubcommand {
    /// Pretrain a causal LM over `{"text": "..."}` JSONL data.
    Pretrain(TrainArgs),
    /// Full-parameter supervised fine-tuning over conversation JSONL data.
    Sft(TrainArgs),
    /// Frozen-base LoRA fine-tuning over conversation JSONL data.
    Lora(LoraTrainArgs),
    /// Direct Preference Optimization over chosen/rejected conversation pairs.
    Dpo(DpoTrainArgs),
    /// White-box knowledge distillation from a frozen teacher model.
    Distill(DistillTrainArgs),
    /// Group Relative Policy Optimization (GRPO / CISPO) with rule-based rewards.
    Grpo(GrpoTrainArgs),
}

#[derive(Debug, Subcommand)]
pub(crate) enum LoraSubcommand {
    /// Merge a LoRA safetensors adapter into a base model safetensors file.
    Merge(LoraMergeArgs),
}

#[derive(Debug, Args)]
pub(crate) struct LoraMergeArgs {
    /// Base model weights safetensors file.
    #[arg(long)]
    pub base: PathBuf,
    /// LoRA adapter weights safetensors file.
    #[arg(long)]
    pub lora: PathBuf,
    /// Output merged safetensors file path.
    #[arg(long)]
    pub out: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct LoraTrainArgs {
    #[command(flatten)]
    pub common: TrainArgs,
    /// LoRA bottleneck rank (default 16).
    #[arg(long, default_value_t = 16)]
    pub lora_rank: usize,
    /// LoRA alpha numerator (defaults to `--lora-rank`, i.e. scaling = 1.0).
    #[arg(long)]
    pub lora_alpha: Option<f64>,
}

#[derive(Debug, Args)]
pub(crate) struct TrainArgs {
    /// Recompute decoder layers during backward to reduce activation memory.
    #[arg(long, default_value_t = false)]
    pub grad_checkpoint: bool,
    /// Enable fused CUDA training operations (CPU keeps the reference path).
    #[arg(long, default_value = "on", value_parser = ["on", "off"])]
    pub fused_ops: String,
    /// Input JSONL dataset path.
    #[arg(long)]
    pub data: PathBuf,
    /// Tokenizer directory (or direct `tokenizer.json` file path).
    #[arg(long)]
    pub tokenizer: PathBuf,
    /// Output root directory (writes `out/<name>.safetensors` and `checkpoints/<name>_resume/`).
    #[arg(long, default_value = ".")]
    pub out: PathBuf,
    /// Optional explicit checkpoints directory override.
    #[arg(long)]
    pub checkpoints_dir: Option<PathBuf>,
    /// Override weight/checkpoint base name (defaults to `<mode>_<hidden>[_moe]`).
    #[arg(long)]
    pub name: Option<String>,
    /// Named model & training preset (`tiny`, `mini`, `small`).
    #[arg(long)]
    pub preset: Option<Preset>,
    /// Hidden width (`d_model`).
    #[arg(long)]
    pub hidden_size: Option<usize>,
    /// Number of transformer decoder layers.
    #[arg(long, alias = "num-hidden-layers")]
    pub layers: Option<usize>,
    /// Enable Mixture-of-Experts MLP layers.
    #[arg(long, default_value_t = false)]
    pub moe: bool,
    /// Maximum sequence length.
    #[arg(long)]
    pub max_seq_len: Option<usize>,
    /// Micro-batch size per forward/backward pass.
    #[arg(long)]
    pub batch_size: Option<usize>,
    /// Gradient accumulation micro-steps per optimizer step.
    #[arg(long)]
    pub accum_steps: Option<usize>,
    /// Number of training epochs.
    #[arg(long)]
    pub epochs: Option<u64>,
    /// Optional hard cap on total optimizer steps.
    #[arg(long)]
    pub max_steps: Option<usize>,
    /// Peak learning rate.
    #[arg(long)]
    pub lr: Option<f64>,
    /// Linear warmup ratio of total optimizer steps.
    #[arg(long, default_value_t = 0.0)]
    pub warmup_ratio: f64,
    /// Decoupled AdamW weight decay.
    #[arg(long, default_value_t = 0.01)]
    pub weight_decay: f64,
    /// Global L2 gradient clipping threshold (`<= 0` disables clipping).
    #[arg(long, default_value_t = 1.0)]
    pub grad_clip: f64,
    /// Maximum consecutive non-finite steps before aborting.
    #[arg(long, default_value_t = 20)]
    pub max_consecutive_skips: usize,
    /// Deterministic RNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Compute device (`auto`, `cpu`, `cuda:N`, `metal`).
    #[arg(long, default_value = "auto")]
    pub device: DeviceSpec,
    /// Compute precision (`f32`, `bf16`, `f16`).
    #[arg(long, default_value = "f32")]
    pub dtype: TrainDType,
    /// Master parameter storage precision (`f32`, `bf16`, `f16`; default `f32` for true mixed precision).
    #[arg(long, default_value = "f32")]
    pub param_dtype: TrainDType,
    /// Inference weight export precision (`f16`, `bf16`, `f32`; default `f16`).
    #[arg(long, default_value = "f16")]
    pub save_dtype: TrainDType,
    /// Save checkpoint every N optimizer steps.
    #[arg(long, default_value_t = 1000)]
    pub save_interval: usize,
    /// Log metrics every N optimizer steps.
    #[arg(long, default_value_t = 10)]
    pub log_interval: usize,
    /// Optional initial weights `.safetensors` to start from (e.g., pretrain weights for SFT/LoRA).
    #[arg(long)]
    pub from_weight: Option<PathBuf>,
    /// Resume from `<checkpoints>/<name>_resume/` (flag only) or an explicit resume directory path.
    #[arg(long, num_args = 0..=1, default_missing_value = "auto")]
    pub resume: Option<String>,
    /// Enable synchronized per-phase and single-step per-op profiling (also `RUSTRAL_PROFILE=1`).
    #[arg(long, default_value_t = false)]
    pub profile: bool,
    /// Query chunk size for memory-lean attention (`0` disables chunking, default `128`).
    #[arg(long, default_value_t = 128)]
    pub attn_chunk: usize,
}

pub(crate) fn dispatch_train(mode: TrainSubcommand) -> Result<()> {
    match mode {
        TrainSubcommand::Pretrain(args) => run_train(TrainMode::Pretrain, args, None),
        TrainSubcommand::Sft(args) => run_train(TrainMode::Sft, args, None),
        TrainSubcommand::Lora(args) => {
            let lora_cfg = LoraConfig::new(args.lora_rank, args.lora_alpha);
            run_train(TrainMode::Lora, args.common, Some(lora_cfg))
        }
        TrainSubcommand::Dpo(args) => run_dpo_cmd(args),
        TrainSubcommand::Distill(args) => run_distill_cmd(args),
        TrainSubcommand::Grpo(args) => run_grpo_cmd(args),
    }
}

pub(crate) fn build_train_config(
    mode: TrainMode,
    args: &TrainArgs,
    lora_config: Option<LoraConfig>,
    vocab_size: usize,
) -> Result<TrainConfig> {
    let preset_defaults = args.preset.map(Preset::defaults);

    let hidden_size = args
        .hidden_size
        .or_else(|| preset_defaults.map(|p| p.hidden_size))
        .unwrap_or(768);
    let layers = args
        .layers
        .or_else(|| preset_defaults.map(|p| p.num_hidden_layers))
        .unwrap_or(8);
    let max_seq_len = args
        .max_seq_len
        .or_else(|| preset_defaults.map(|p| p.max_seq_len))
        .unwrap_or_else(|| mode.default_max_seq_len());
    let batch_size = args
        .batch_size
        .or_else(|| preset_defaults.map(|p| p.batch_size))
        .unwrap_or_else(|| mode.default_batch_size());
    let accum_steps = args
        .accum_steps
        .or_else(|| preset_defaults.map(|p| p.accum_steps))
        .unwrap_or_else(|| mode.default_accum_steps());
    let epochs = args
        .epochs
        .or_else(|| preset_defaults.map(|p| p.epochs))
        .unwrap_or_else(|| mode.default_epochs());
    let lr = args
        .lr
        .or_else(|| {
            if mode == TrainMode::Pretrain {
                preset_defaults.map(|p| p.lr)
            } else {
                None
            }
        })
        .unwrap_or_else(|| mode.default_lr());

    let model_config = build_model_config(
        hidden_size,
        layers,
        args.moe,
        vocab_size,
        max_seq_len,
        args.preset,
    )?;

    let run_name = args.name.clone().unwrap_or_else(|| {
        let moe_suffix = if args.moe { "_moe" } else { "" };
        format!(
            "{}_{}{}",
            mode.default_weight_prefix(),
            hidden_size,
            moe_suffix
        )
    });

    let resume = args.resume.as_deref().map(|raw| {
        if raw.eq_ignore_ascii_case("auto") {
            ResumeSource::Auto
        } else {
            ResumeSource::Path(PathBuf::from(raw))
        }
    });

    Ok(TrainConfig {
        mode,
        preset: args.preset,
        model_config,
        lora_config,
        out_dir: args.out.clone(),
        checkpoints_dir: args.checkpoints_dir.clone(),
        run_name,
        from_weight: args.from_weight.clone(),
        resume,
        device: args.device,
        dtype: args.dtype,
        save_dtype: args.save_dtype,
        epochs,
        max_steps: args.max_steps,
        stop_after_steps: None,
        batch_size,
        accum_steps,
        lr,
        warmup_ratio: args.warmup_ratio,
        weight_decay: args.weight_decay,
        grad_clip: args.grad_clip,
        max_consecutive_skips: args.max_consecutive_skips,
        seed: args.seed,
        log_interval: args.log_interval,
        save_interval: args.save_interval,
        max_seq_len,
        enable_checkpointing: true,
    })
}

fn run_train(mode: TrainMode, args: TrainArgs, lora_config: Option<LoraConfig>) -> Result<()> {
    rustral_model::fused::set_enabled(args.fused_ops == "on");
    rustral_model::activation_checkpoint::set_enabled(args.grad_checkpoint);
    let tokenizer = load_tokenizer(&args.tokenizer)?;
    let config = build_train_config(mode, &args, lora_config, tokenizer.vocab_size())?;
    let options = TrainRuntimeOptions {
        profile: args.profile,
        param_dtype: args.param_dtype,
        attn_chunk_size: args.attn_chunk,
    };
    let mut hooks = TrainHooks {
        cancel: Some(install_cancel_handler()),
        loss_hook: None,
    };

    let (report, _state) = match mode {
        TrainMode::Pretrain => {
            let ds = PretrainDataset::new(&args.data, Arc::clone(&tokenizer), config.max_seq_len)
                .with_context(|| {
                format!("failed to open pretrain data {}", args.data.display())
            })?;
            let source =
                PretrainBatchSource::new(&ds, config.batch_size, config.seed, true, false)?;
            TrainLoop::run_with_options(&config, &source, &mut hooks, &options)?
        }
        TrainMode::Sft | TrainMode::Lora => {
            let mut sft_cfg = SftConfig::new(config.max_seq_len);
            sft_cfg.seed = config.seed;
            let ds = SftDataset::new(&args.data, Arc::clone(&tokenizer), sft_cfg)
                .with_context(|| format!("failed to open SFT data {}", args.data.display()))?;
            let source = SftBatchSource::new(&ds, config.batch_size, config.seed, true, false)?;
            TrainLoop::run_with_options(&config, &source, &mut hooks, &options)?
        }
        TrainMode::Dpo | TrainMode::Distill | TrainMode::Grpo => {
            unreachable!("post-training modes dispatch through posttrain.rs")
        }
    };

    info!(
        "finished mode={} steps={} skipped={} interrupted={} weights={:?} resume_dir={:?}",
        mode,
        report.final_step,
        report.skipped_steps,
        report.interrupted,
        report.last_weights_path,
        report.last_resume_dir
    );
    Ok(())
}

pub(crate) fn run_lora_merge(args: LoraMergeArgs) -> Result<()> {
    if let Some(parent) = args.out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    merge_lora_files(&args.base, &args.lora, &args.out).with_context(|| {
        format!(
            "failed to merge LoRA '{}' into base '{}'",
            args.lora.display(),
            args.base.display()
        )
    })?;
    info!("merged LoRA weights written to {}", args.out.display());
    Ok(())
}
