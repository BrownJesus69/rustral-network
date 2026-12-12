//! Unified training loop shared by `pretrain`, `sft`, `lora`, `dpo`, `distill`, and `grpo`.

use std::sync::atomic::Ordering;

use candle_core::{DType, Device};
use rustral_data::TrainBatch;
use rustral_model::{causal_lm_loss, RustralModel};
use tracing::{info, warn};

use crate::batch_source::{BatchSource, LmBatchSourceAdapter, TrainBatchSource};
use crate::checkpoint::{
    load_resume_state, resolve_output_dirs, restore_checkpoint, save_checkpoint, ResumeState,
};
use crate::config::{StepLoss, StepObjective, TrainConfig, TrainHooks, TrainReport, TrainState};
use crate::device::resolve_device;
use crate::error::{Result, TrainError};
use crate::init::{build_model_and_varmap, count_varmap_elems, resolve_resume_dir};
use crate::optim::{get_lr, AdamW, AdamWConfig, GradAccumulator};
use crate::summary::{compute_param_counts, RunSummary, ThroughputMonitor};

/// Default causal language modeling objective used by `pretrain`, `sft`, and `lora`.
struct CausalLmObjective;

impl StepObjective for CausalLmObjective {
    fn compute_loss(
        &mut self,
        model: &RustralModel,
        batch: &TrainBatch,
        device: &Device,
        _next_step: usize,
    ) -> Result<StepLoss> {
        let TrainBatch::Lm(lm_batch) = batch else {
            return Err(TrainError::InvalidConfig(
                "CausalLmObjective requires TrainBatch::Lm".to_string(),
            ));
        };
        let (bsz, seq_len) = lm_batch.dims()?;
        let input_ids = lm_batch.input_ids.to_device(device)?;
        let labels = lm_batch.labels.to_device(device)?;
        let out = model.forward(&input_ids, None, None, true)?;
        let lm_loss = causal_lm_loss(&out.logits, &labels)?;
        let aux_val = out.aux_loss.to_dtype(DType::F32)?.to_scalar::<f32>()?;
        let total = (lm_loss + &out.aux_loss)?;
        Ok(StepLoss {
            loss: total,
            aux_loss: aux_val,
            num_tokens: bsz * seq_len,
            metrics: Vec::new(),
        })
    }
}

/// Shared trainer executing all training modes through a single gradient/optimizer path.
pub struct TrainLoop;

impl TrainLoop {
    /// Builds model/optimizer state and executes causal-LM training (`pretrain`, `sft`, `lora`).
    pub fn run(
        config: &TrainConfig,
        source: &dyn BatchSource,
        hooks: &mut TrainHooks,
    ) -> Result<(TrainReport, TrainState)> {
        let adapter = LmBatchSourceAdapter::new(source);
        let mut objective = CausalLmObjective;
        Self::run_objective(config, &adapter, &mut objective, hooks)
    }

    /// Builds model/optimizer state and executes training for any [`StepObjective`] over a
    /// [`TrainBatchSource`] through the single gradient accumulation, clipping, NaN-guard,
    /// optimizer step, and checkpointing code path.
    pub fn run_objective(
        config: &TrainConfig,
        source: &dyn TrainBatchSource,
        objective: &mut dyn StepObjective,
        hooks: &mut TrainHooks,
    ) -> Result<(TrainReport, TrainState)> {
        config.validate()?;
        let resolved = resolve_device(config.device, config.dtype)?;
        if !resolved.device.is_cpu() {
            resolved.device.set_seed(config.seed)?;
        }

        let (_, ckpt_dir) = resolve_output_dirs(&config.out_dir, config.checkpoints_dir.as_deref());
        let resume_dir = resolve_resume_dir(config.resume.as_ref(), &ckpt_dir, &config.run_name)?;
        let resume_meta = match &resume_dir {
            Some(dir) => Some(load_resume_state(dir)?),
            None => None,
        };

        let model_cfg = resume_meta
            .as_ref()
            .map(|s| s.model_config.clone())
            .unwrap_or_else(|| config.model_config.clone());
        let lora_cfg = resume_meta
            .as_ref()
            .and_then(|s| s.lora_config.clone())
            .or_else(|| config.lora_config.clone());

        let (model, trainable_varmap) = build_model_and_varmap(
            config,
            &model_cfg,
            lora_cfg.as_ref(),
            resume_dir.is_some(),
            resolved.dtype,
            &resolved.device,
        )?;

        let mut optimizer = AdamW::from_varmap(
            &trainable_varmap,
            AdamWConfig {
                lr: config.lr,
                weight_decay: config.weight_decay,
                ..AdamWConfig::default()
            },
        )?;

        let (mut global_step, start_epoch, start_sampler_pos, mut skipped_steps, mut consec_skips) =
            if let Some(ref dir) = resume_dir {
                let state = restore_checkpoint(
                    dir,
                    &trainable_varmap,
                    &mut optimizer,
                    resolved.dtype,
                    &resolved.device,
                )?;
                info!(
                    "resumed from {} (epoch={}, step={}, sampler_pos={}, skipped={})",
                    dir.display(),
                    state.epoch,
                    state.step,
                    state.sampler_position,
                    state.skipped_steps
                );
                (
                    state.step,
                    state.epoch,
                    state.sampler_position,
                    state.skipped_steps,
                    state.consecutive_skipped_steps,
                )
            } else {
                (0usize, 0u64, 0usize, 0usize, 0usize)
            };

        objective.on_init(&model, &trainable_varmap, resolved.dtype, &resolved.device)?;

        let opt_per_epoch = source
            .micro_batches_per_epoch()
            .div_ceil(config.accum_steps)
            .max(1);
        let total_steps = config
            .max_steps
            .unwrap_or_else(|| opt_per_epoch.saturating_mul(config.epochs as usize))
            .max(1);

        let summary = RunSummary {
            mode: config.mode,
            preset: config.preset,
            params: compute_param_counts(&model_cfg, count_varmap_elems(&trainable_varmap)?),
            use_moe: model_cfg.use_moe,
            tokens_per_opt_step: config.batch_size * config.accum_steps * config.max_seq_len,
            total_steps,
            epochs: config.epochs,
            max_seq_len: config.max_seq_len,
            dtype: resolved.train_dtype,
            device: resolved.device_label.clone(),
        };
        summary.log();

        let mut monitor = ThroughputMonitor::new();
        let mut grad_acc = GradAccumulator::new();
        let mut loss_history = Vec::new();
        let mut initial_loss = None;
        let mut final_loss = None;
        let mut epochs_completed = start_epoch;
        let mut interrupted = false;
        let mut steps_this_run = 0usize;
        let mut last_saved_step: Option<usize> = None;
        let mut last_weights_path = None;
        let mut last_resume_dir = None;

        'outer: for epoch in start_epoch..config.epochs {
            let resume_pos = if epoch == start_epoch {
                start_sampler_pos
            } else {
                0
            };
            let mut iter = source.open_epoch(epoch, resume_pos)?;
            let mut micro_in_window = 0usize;
            let mut window_loss_sum = 0.0_f64;
            let mut window_aux_sum = 0.0_f64;
            let mut window_tokens = 0usize;
            let mut window_nonfinite = false;

            loop {
                let next_item = iter.next_batch();
                let epoch_ended = next_item.is_none();

                if let Some(batch_res) = next_item {
                    let batch = batch_res?;
                    let step_out = objective.compute_loss(
                        &model,
                        &batch,
                        &resolved.device,
                        global_step + 1,
                    )?;
                    window_tokens += step_out.num_tokens;
                    let mut total_loss = step_out.loss;
                    if let Some(hook) = hooks.loss_hook.as_mut() {
                        total_loss = hook(global_step + 1, total_loss)?;
                    }

                    let loss_val = total_loss.to_dtype(DType::F32)?.to_scalar::<f32>()?;
                    window_loss_sum += loss_val as f64;
                    window_aux_sum += step_out.aux_loss as f64;
                    micro_in_window += 1;

                    if !loss_val.is_finite() {
                        window_nonfinite = true;
                    } else {
                        let scaled = (&total_loss / (config.accum_steps as f64))?;
                        let grads = scaled.backward()?;
                        grad_acc.accumulate(optimizer.params(), &grads)?;
                    }
                }

                let trigger_step =
                    micro_in_window == config.accum_steps || (epoch_ended && micro_in_window > 0);
                if trigger_step {
                    global_step += 1;
                    steps_this_run += 1;
                    let avg_loss = (window_loss_sum / (micro_in_window as f64)) as f32;
                    let avg_aux = (window_aux_sum / (micro_in_window as f64)) as f32;
                    let grad_norm = grad_acc.clip_global_norm(config.grad_clip)?;
                    let lr = get_lr(global_step, total_steps, config.lr, config.warmup_ratio);

                    if window_nonfinite || !grad_norm.is_finite() {
                        skipped_steps += 1;
                        consec_skips += 1;
                        grad_acc.clear();
                        warn!(
                            step = global_step,
                            skipped_steps,
                            consecutive_skipped_steps = consec_skips,
                            loss = avg_loss,
                            grad_norm,
                            "non-finite loss or gradient norm; skipping optimizer step"
                        );
                        if consec_skips >= config.max_consecutive_skips {
                            return Err(TrainError::TooManySkippedSteps {
                                consecutive: consec_skips,
                                total: skipped_steps,
                            });
                        }
                    } else {
                        optimizer.set_lr(lr);
                        optimizer.step_grads(&grad_acc.take())?;
                        objective.on_optimizer_step(&model, global_step)?;
                        consec_skips = 0;
                        if initial_loss.is_none() {
                            initial_loss = Some(avg_loss);
                        }
                        final_loss = Some(avg_loss);
                    }

                    loss_history.push(avg_loss);
                    let tp = monitor.record_step(global_step, total_steps, window_tokens);
                    let cancelled = hooks
                        .cancel
                        .as_ref()
                        .is_some_and(|flag| flag.load(Ordering::Relaxed));
                    let reached_max = global_step >= total_steps;
                    let reached_stop = config
                        .stop_after_steps
                        .is_some_and(|limit| steps_this_run >= limit);
                    let is_final = cancelled || reached_max || reached_stop;

                    if global_step % config.log_interval == 0 || is_final {
                        info!(
                            "epoch={}/{} step={}/{} loss={:.4} aux_loss={:.4} lr={:.6e} grad_norm={:.4} tok/s={:.1} skipped={}",
                            epoch + 1,
                            config.epochs,
                            global_step,
                            total_steps,
                            avg_loss,
                            avg_aux,
                            lr,
                            grad_norm,
                            tp.step_tok_per_sec,
                            skipped_steps
                        );
                    }

                    if config.enable_checkpointing
                        && (global_step % config.save_interval == 0 || is_final)
                        && last_saved_step != Some(global_step)
                    {
                        let ckpt_state = ResumeState {
                            mode: config.mode,
                            step: global_step,
                            epoch,
                            sampler_position: iter.sampler_position(),
                            seed: config.seed,
                            optimizer_step: optimizer.step_count(),
                            skipped_steps,
                            consecutive_skipped_steps: consec_skips,
                            model_config: model_cfg.clone(),
                            lora_config: lora_cfg.clone(),
                        };
                        let saved = save_checkpoint(
                            &config.out_dir,
                            config.checkpoints_dir.as_deref(),
                            &config.run_name,
                            &model,
                            &trainable_varmap,
                            &optimizer,
                            &ckpt_state,
                            config.save_dtype,
                        )?;
                        last_saved_step = Some(global_step);
                        last_weights_path = Some(saved.weights_path);
                        last_resume_dir = Some(saved.resume_dir);
                    }

                    micro_in_window = 0;
                    window_loss_sum = 0.0;
                    window_aux_sum = 0.0;
                    window_tokens = 0;
                    window_nonfinite = false;

                    if cancelled {
                        warn!("interrupt received; checkpoint saved cleanly, exiting");
                        interrupted = true;
                        break 'outer;
                    }
                    if reached_max || reached_stop {
                        break 'outer;
                    }
                }

                if epoch_ended {
                    epochs_completed = epoch + 1;
                    break;
                }
            }
        }

        if config.enable_checkpointing && global_step > 0 && last_saved_step != Some(global_step) {
            let ckpt_state = ResumeState {
                mode: config.mode,
                step: global_step,
                epoch: epochs_completed,
                sampler_position: 0,
                seed: config.seed,
                optimizer_step: optimizer.step_count(),
                skipped_steps,
                consecutive_skipped_steps: consec_skips,
                model_config: model_cfg,
                lora_config: lora_cfg,
            };
            let saved = save_checkpoint(
                &config.out_dir,
                config.checkpoints_dir.as_deref(),
                &config.run_name,
                &model,
                &trainable_varmap,
                &optimizer,
                &ckpt_state,
                config.save_dtype,
            )?;
            last_weights_path = Some(saved.weights_path);
            last_resume_dir = Some(saved.resume_dir);
        }

        Ok((
            TrainReport {
                final_step: global_step,
                epochs_completed,
                initial_loss,
                final_loss,
                loss_history,
                skipped_steps,
                consecutive_skipped_steps: consec_skips,
                interrupted,
                last_weights_path,
                last_resume_dir,
            },
            TrainState {
                model,
                trainable_varmap,
                optimizer,
            },
        ))
    }
}
