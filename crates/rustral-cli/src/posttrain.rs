//! Post-training CLI subcommands (`rustral train dpo|distill|grpo`).

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::Args;
use rustral_data::{DpoConfig, DpoDataset, PromptConfig, PromptDataset, SftConfig, SftDataset};
use rustral_train::{
    build_model_config, build_reward_fn, run_distill, run_dpo, run_grpo, DistillTrainerConfig,
    DpoBatchSource, DpoTrainerConfig, GrpoLossType, GrpoTrainerConfig, PromptBatchSource,
    SftBatchSource, TrainDType, TrainHooks, TrainMode, DEFAULT_LOGPROB_CHUNK,
};
use tracing::info;

use crate::train::{build_train_config, TrainArgs};
use crate::{install_cancel_handler, load_tokenizer};

/// Arguments for `rustral train dpo`.
#[derive(Debug, Args)]
pub(crate) struct DpoTrainArgs {
    #[command(flatten)]
    pub common: TrainArgs,
    /// DPO inverse temperature beta (default `0.1`).
    #[arg(long, default_value_t = 0.1)]
    pub beta: f64,
    /// Optional frozen reference weights `.safetensors` (defaults to `--from-weight` or policy init).
    #[arg(long)]
    pub ref_weight: Option<PathBuf>,
    /// Cache frozen reference sequence logprobs per batch (optional dtype: `bf16` or `f32`, default `bf16` when flag is passed).
    #[arg(long, num_args = 0..=1, default_missing_value = "bf16")]
    pub ref_cache: Option<TrainDType>,
    /// Sequence chunk size for chunked log-probability projection (default `256`).
    #[arg(long, default_value_t = DEFAULT_LOGPROB_CHUNK)]
    pub logprob_chunk: usize,
}

/// Arguments for `rustral train distill`.
#[derive(Debug, Args)]
pub(crate) struct DistillTrainArgs {
    #[command(flatten)]
    pub common: TrainArgs,
    /// Frozen teacher hidden width (defaults to student `--hidden-size`).
    #[arg(long)]
    pub teacher_hidden_size: Option<usize>,
    /// Frozen teacher decoder layers (defaults to student `--layers`).
    #[arg(long, alias = "teacher-num-layers")]
    pub teacher_layers: Option<usize>,
    /// Enable MoE layers on the frozen teacher model.
    #[arg(long, default_value_t = false)]
    pub teacher_moe: bool,
    /// Optional safetensors weights file for the frozen teacher model.
    #[arg(long, alias = "from-teacher-weight")]
    pub teacher_weight: Option<PathBuf>,
    /// CE vs KL interpolation weight `alpha * CE + (1 - alpha) * KL` (default `0.5`).
    #[arg(long, default_value_t = 0.5)]
    pub alpha: f64,
    /// Distillation softmax temperature `T` (KL scaled by `T^2`, default `1.5`).
    #[arg(long, default_value_t = 1.5)]
    pub temperature: f64,
    /// Sequence chunk size for chunked logits projection (default `256`).
    #[arg(long, default_value_t = DEFAULT_LOGPROB_CHUNK)]
    pub logprob_chunk: usize,
}

/// Arguments for `rustral train grpo`.
#[derive(Debug, Args)]
pub(crate) struct GrpoTrainArgs {
    #[command(flatten)]
    pub common: TrainArgs,
    /// Policy optimization loss variant (`grpo` or `cispo`, default `grpo`).
    #[arg(long, default_value = "grpo")]
    pub loss_type: GrpoLossType,
    /// Number of sampled completions generated per prompt (default `4`).
    #[arg(long, default_value_t = 4)]
    pub num_generations: usize,
    /// Maximum newly generated tokens per rollout (default `64`).
    #[arg(long, default_value_t = 64)]
    pub max_gen_len: usize,
    /// Rollout sampling temperature (default `0.8`).
    #[arg(long, default_value_t = 0.8)]
    pub temperature: f64,
    /// Rollout top-k cutoff (`0` disables, default `50`).
    #[arg(long, default_value_t = 50)]
    pub top_k: usize,
    /// Rollout nucleus top-p cutoff (default `0.95`).
    #[arg(long, default_value_t = 0.95)]
    pub top_p: f64,
    /// Reference KL penalty coefficient `beta` (default `0.1`).
    #[arg(long, default_value_t = 0.1)]
    pub beta: f64,
    /// GRPO PPO clipping epsilon (default `0.2`).
    #[arg(long, default_value_t = 0.2)]
    pub epsilon: f64,
    /// CISPO upper clamp on the detached importance ratio (default `5.0`).
    #[arg(long, default_value_t = 5.0)]
    pub epsilon_high: f64,
    /// Built-in reward name or comma-separated list (`length`, `format`, `arithmetic`, `json`).
    #[arg(long, default_value = "format,length")]
    pub reward: String,
    /// Optional frozen reference weights `.safetensors` (defaults to `--from-weight` or policy init).
    #[arg(long)]
    pub ref_weight: Option<PathBuf>,
    /// Probability of opening `<think>` on conversation prompts (default `0.0`).
    #[arg(long, default_value_t = 0.0)]
    pub thinking_ratio: f64,
    /// Sequence chunk size for chunked log-probability projection (default `256`).
    #[arg(long, default_value_t = DEFAULT_LOGPROB_CHUNK)]
    pub logprob_chunk: usize,
}

pub(crate) fn run_dpo_cmd(args: DpoTrainArgs) -> Result<()> {
    let tokenizer = load_tokenizer(&args.common.tokenizer)?;
    let config = build_train_config(TrainMode::Dpo, &args.common, None, tokenizer.vocab_size())?;
    let mut hooks = TrainHooks {
        cancel: Some(install_cancel_handler()),
        loss_hook: None,
    };

    let mut dpo_data_cfg = DpoConfig::new(config.max_seq_len);
    dpo_data_cfg.seed = config.seed;
    let ds = DpoDataset::new(&args.common.data, Arc::clone(&tokenizer), dpo_data_cfg)
        .with_context(|| format!("failed to open DPO data {}", args.common.data.display()))?;
    let source = DpoBatchSource::new(&ds, config.batch_size, config.seed, true, false)?;

    let dpo_cfg = DpoTrainerConfig {
        beta: args.beta,
        chunk_size: args.logprob_chunk,
        ref_weight: args.ref_weight,
        ref_cache_dtype: args.ref_cache,
    };
    let (report, _state, margins) = run_dpo(&config, dpo_cfg, &source, &mut hooks)?;
    info!(
        "finished mode=dpo steps={} final_margin={:?} skipped={} weights={:?}",
        report.final_step,
        margins.last(),
        report.skipped_steps,
        report.last_weights_path
    );
    Ok(())
}

pub(crate) fn run_distill_cmd(args: DistillTrainArgs) -> Result<()> {
    let tokenizer = load_tokenizer(&args.common.tokenizer)?;
    let config = build_train_config(
        TrainMode::Distill,
        &args.common,
        None,
        tokenizer.vocab_size(),
    )?;
    let mut hooks = TrainHooks {
        cancel: Some(install_cancel_handler()),
        loss_hook: None,
    };

    let teacher_hidden = args
        .teacher_hidden_size
        .unwrap_or(config.model_config.hidden_size);
    let teacher_layers = args
        .teacher_layers
        .unwrap_or(config.model_config.num_hidden_layers);
    let teacher_cfg = build_model_config(
        teacher_hidden,
        teacher_layers,
        args.teacher_moe,
        tokenizer.vocab_size(),
        config.max_seq_len,
        args.common.preset,
    )?;

    let mut sft_cfg = SftConfig::new(config.max_seq_len);
    sft_cfg.seed = config.seed;
    let ds = SftDataset::new(&args.common.data, Arc::clone(&tokenizer), sft_cfg)
        .with_context(|| format!("failed to open distill data {}", args.common.data.display()))?;
    let source = SftBatchSource::new(&ds, config.batch_size, config.seed, true, false)?;

    let distill_cfg = DistillTrainerConfig {
        teacher_config: teacher_cfg,
        teacher_weight: args.teacher_weight,
        alpha: args.alpha,
        temperature: args.temperature,
        chunk_size: args.logprob_chunk,
        teacher_seed: config.seed.wrapping_add(1000),
    };
    let (report, _state, comps) = run_distill(&config, distill_cfg, &source, &mut hooks)?;
    info!(
        "finished mode=distill steps={} last_ce_kl={:?} skipped={} weights={:?}",
        report.final_step,
        comps.last(),
        report.skipped_steps,
        report.last_weights_path
    );
    Ok(())
}

pub(crate) fn run_grpo_cmd(args: GrpoTrainArgs) -> Result<()> {
    let tokenizer = load_tokenizer(&args.common.tokenizer)?;
    let mut config =
        build_train_config(TrainMode::Grpo, &args.common, None, tokenizer.vocab_size())?;
    let total_ctx = config.max_seq_len + args.max_gen_len;
    if total_ctx > config.model_config.max_position_embeddings {
        config.model_config.max_position_embeddings = total_ctx;
    }

    let mut hooks = TrainHooks {
        cancel: Some(install_cancel_handler()),
        loss_hook: None,
    };

    let mut prompt_cfg = PromptConfig::new(config.max_seq_len);
    prompt_cfg.thinking_ratio = args.thinking_ratio;
    prompt_cfg.seed = config.seed;
    let ds = PromptDataset::new(&args.common.data, Arc::clone(&tokenizer), prompt_cfg)
        .with_context(|| format!("failed to open GRPO prompts {}", args.common.data.display()))?;
    let source = PromptBatchSource::new(&ds, config.batch_size, config.seed, true, false)?;
    let reward_fn = build_reward_fn(&args.reward)?;

    let grpo_cfg = GrpoTrainerConfig {
        loss_type: args.loss_type,
        num_generations: args.num_generations,
        max_gen_len: args.max_gen_len,
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
        beta: args.beta,
        epsilon: args.epsilon,
        epsilon_high: args.epsilon_high,
        chunk_size: args.logprob_chunk,
        eos_token_id: Some(tokenizer.eos_id()),
        pad_token_id: tokenizer.pad_id(),
        ref_weight: args.ref_weight,
        seed: config.seed,
    };

    let (report, _state, rewards) = run_grpo(
        &config,
        grpo_cfg,
        Box::new(Arc::clone(&tokenizer)),
        reward_fn,
        &source,
        &mut hooks,
    )?;
    info!(
        "finished mode=grpo loss_type={} steps={} last_reward={:?} skipped={} weights={:?}",
        args.loss_type,
        report.final_step,
        rewards.last(),
        report.skipped_steps,
        report.last_weights_path
    );
    Ok(())
}
