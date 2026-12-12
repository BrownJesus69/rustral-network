//! Unified training loop shared by `pretrain`, `sft`, `lora`, `dpo`, `distill`, and `grpo`.

use std::sync::atomic::Ordering;

use candle_core::DType;
use tracing::{info, warn};

use crate::batch_source::{BatchSource, LmBatchSourceAdapter, TrainBatchSource};
use crate::causal_lm::CausalLmObjective;
use crate::checkpoint::save_step_checkpoint;
use crate::config::{
    StepObjective, TrainConfig, TrainHooks, TrainReport, TrainRuntimeOptions, TrainState,
};
use crate::device::log_device_memory;
use crate::error::{Result, TrainError};
use crate::init::{bootstrap_training, BootstrapState};
use crate::optim::{get_lr, GradAccumulator};
use crate::profiler::{StepPhaseTimings, TrainProfiler};
use crate::summary::ThroughputMonitor;

/// Shared trainer executing all training modes through a single gradient/optimizer path.
pub struct TrainLoop;

impl TrainLoop {
    /// Builds model/optimizer state and executes causal-LM training (`pretrain`, `sft`, `lora`).
    pub fn run(
        config: &TrainConfig,
        source: &dyn BatchSource,
        hooks: &mut TrainHooks,
    ) -> Result<(TrainReport, TrainState)> {
        Self::run_with_options(config, source, hooks, &TrainRuntimeOptions::default())
    }

    /// Executes causal-LM training with additional [`TrainRuntimeOptions`] (e.g. `--profile`).
    pub fn run_with_options(
        config: &TrainConfig,
        source: &dyn BatchSource,
        hooks: &mut TrainHooks,
        options: &TrainRuntimeOptions,
    ) -> Result<(TrainReport, TrainState)> {
        let adapter = LmBatchSourceAdapter::new(source);
        let mut objective = CausalLmObjective::default();
        Self::run_objective_with_options(config, &adapter, &mut objective, hooks, options)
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
        Self::run_objective_with_options(
            config,
            source,
            objective,
            hooks,
            &TrainRuntimeOptions::default(),
        )
    }

    /// Executes training for any [`StepObjective`] with additional [`TrainRuntimeOptions`].
    pub fn run_objective_with_options(
        config: &TrainConfig,
        source: &dyn TrainBatchSource,
        objective: &mut dyn StepObjective,
        hooks: &mut TrainHooks,
        options: &TrainRuntimeOptions,
    ) -> Result<(TrainReport, TrainState)> {
        let BootstrapState {
            resolved,
            compute_dtype,
            use_mixed_precision,
            model_cfg,
            lora_cfg,
            model,
            trainable_varmap,
            mut optimizer,
            mut global_step,
            start_epoch,
            start_sampler_pos,
            mut skipped_steps,
            mut consec_skips,
            total_steps,
        } = bootstrap_training(config, source.micro_batches_per_epoch(), objective, options)?;

        let mut monitor =
            ThroughputMonitor::new().with_batch_context(config.batch_size, config.max_seq_len);
        let mut profiler = TrainProfiler::new(options.profile);
        let mut logged_step1_fwd_mem = false;
        let mut logged_step1_end_mem = false;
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
            let mut step_timings = StepPhaseTimings::default();

            loop {
                let t_data = profiler.start();
                let next_item = iter.next_batch();
                if let Some(t0) = t_data {
                    step_timings.data_load_ms += t0.elapsed().as_secs_f64() * 1000.0;
                }
                let epoch_ended = next_item.is_none();

                if let Some(batch_res) = next_item {
                    let batch = batch_res?;
                    let cast_model = if use_mixed_precision {
                        profiler.sync(&resolved.device)?;
                        let t_cast = profiler.start();
                        let casted = model.cast_for_step(compute_dtype)?;
                        step_timings.forward_ms += profiler.finish(t_cast, &resolved.device)?;
                        Some(casted)
                    } else {
                        None
                    };
                    let step_model = cast_model.as_ref().unwrap_or(&model);
                    let step_out = objective.compute_loss_profiled(
                        step_model,
                        &batch,
                        &resolved.device,
                        global_step + 1,
                        total_steps,
                        &mut profiler,
                        &mut step_timings,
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
                        if !logged_step1_fwd_mem {
                            logged_step1_fwd_mem = true;
                            log_device_memory("step1_after_fwd", &resolved.device);
                        }
                        profiler.sync(&resolved.device)?;
                        let t_bwd = profiler.start();
                        let scaled = (&total_loss / (config.accum_steps as f64))?;
                        let grads = objective.backward(&scaled)?;
                        grad_acc.accumulate(optimizer.params(), &grads)?;
                        step_timings.backward_ms += profiler.finish(t_bwd, &resolved.device)?;
                    }
                }

                let trigger_step =
                    micro_in_window == config.accum_steps || (epoch_ended && micro_in_window > 0);
                if trigger_step {
                    global_step += 1;
                    steps_this_run += 1;
                    let avg_loss = (window_loss_sum / (micro_in_window as f64)) as f32;
                    let avg_aux = (window_aux_sum / (micro_in_window as f64)) as f32;

                    profiler.sync(&resolved.device)?;
                    let t_clip = profiler.start();
                    let grad_norm = grad_acc.clip_global_norm(config.grad_clip)?;
                    step_timings.grad_clip_ms += profiler.finish(t_clip, &resolved.device)?;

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
                        profiler.sync(&resolved.device)?;
                        let t_opt = profiler.start();
                        optimizer.set_lr(lr);
                        optimizer.step_grads(&grad_acc.take())?;
                        objective.on_optimizer_step(&model, global_step)?;
                        step_timings.optim_step_ms += profiler.finish(t_opt, &resolved.device)?;

                        consec_skips = 0;
                        if initial_loss.is_none() {
                            initial_loss = Some(avg_loss);
                        }
                        final_loss = Some(avg_loss);
                    }

                    if !logged_step1_end_mem {
                        logged_step1_end_mem = true;
                        log_device_memory("after_step1", &resolved.device);
                    }

                    profiler.record_step(&step_timings);
                    step_timings = StepPhaseTimings::default();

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
                        profiler.log_interval(global_step);
                    }

                    if config.enable_checkpointing
                        && (global_step % config.save_interval == 0 || is_final)
                        && last_saved_step != Some(global_step)
                    {
                        let saved = save_step_checkpoint(
                            config,
                            &model,
                            &trainable_varmap,
                            &optimizer,
                            global_step,
                            epoch,
                            iter.sampler_position(),
                            skipped_steps,
                            consec_skips,
                            &model_cfg,
                            &lora_cfg,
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
            let saved = save_step_checkpoint(
                config,
                &model,
                &trainable_varmap,
                &optimizer,
                global_step,
                epochs_completed,
                0,
                skipped_steps,
                consec_skips,
                &model_cfg,
                &lora_cfg,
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
