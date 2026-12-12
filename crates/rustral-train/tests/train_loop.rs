//! Integration tests for `TrainLoop`: overfit, exact resume, NaN/inf guard, and cancellation.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use candle_core::{DType, Tensor};
use rustral_data::Sample;
use rustral_model::RustralConfig;
use rustral_train::{
    varmap_to_cpu_tensors, DeviceSpec, FixedBatchSource, ResumeSource, TrainConfig, TrainDType,
    TrainError, TrainHooks, TrainLoop, TrainMode,
};
use tempfile::TempDir;

fn tiny_model_config() -> RustralConfig {
    let mut cfg = RustralConfig::new(32, 2, false);
    cfg.vocab_size = 64;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 8;
    cfg.intermediate_size = 64;
    cfg.max_position_embeddings = 64;
    cfg
}

fn synthetic_samples(count: usize, seq_len: usize) -> Vec<Sample> {
    (0..count)
        .map(|i| {
            let mut ids = Vec::with_capacity(seq_len);
            for pos in 0..seq_len {
                let tok = ((i * 7 + pos * 3 + 1) % 60 + 3) as i64;
                ids.push(tok);
            }
            Sample {
                labels: ids.clone(),
                input_ids: ids,
            }
        })
        .collect()
}

fn base_train_config(out_dir: PathBuf, max_steps: usize) -> TrainConfig {
    TrainConfig {
        mode: TrainMode::Pretrain,
        preset: None,
        model_config: tiny_model_config(),
        lora_config: None,
        out_dir,
        checkpoints_dir: None,
        run_name: "test_run".to_string(),
        from_weight: None,
        resume: None,
        device: DeviceSpec::Cpu,
        dtype: TrainDType::F32,
        save_dtype: TrainDType::F16,
        epochs: 200,
        max_steps: Some(max_steps),
        stop_after_steps: None,
        batch_size: 8,
        accum_steps: 1,
        lr: 8e-3,
        warmup_ratio: 0.05,
        weight_decay: 0.01,
        grad_clip: 1.0,
        max_consecutive_skips: 20,
        seed: 42,
        log_interval: 50,
        save_interval: 1000,
        max_seq_len: 16,
        enable_checkpointing: false,
    }
}

/// Test (a): tiny model (hidden 32, 2 layers, vocab 64) trained 150 steps on 8 fixed sequences
/// reaches loss < 40% of its initial loss.
#[test]
fn overfit_tiny_model_reaches_under_40_percent_initial_loss() {
    let tmp = TempDir::new().unwrap();
    let samples = synthetic_samples(8, 16);
    let source = FixedBatchSource::new(samples, 8, 42, false, false).unwrap();
    let cfg = base_train_config(tmp.path().to_path_buf(), 150);
    let mut hooks = TrainHooks::default();

    let (report, _state) = TrainLoop::run(&cfg, &source, &mut hooks).unwrap();
    assert_eq!(report.final_step, 150);
    assert_eq!(report.skipped_steps, 0);

    let initial = report.initial_loss.expect("initial loss recorded");
    let final_loss = report.final_loss.expect("final loss recorded");
    assert!(
        final_loss < 0.40 * initial,
        "expected final_loss ({final_loss:.4}) < 40% of initial_loss ({initial:.4})"
    );
}

/// Test (b): run A trains 20 steps straight; run B trains 10 steps, checkpoints, a fresh state
/// resumes and trains 10 more; final weights agree within 1e-5.
#[test]
fn resume_exactness_matches_uninterrupted_run_within_1e5() {
    let tmp_a = TempDir::new().unwrap();
    let tmp_b = TempDir::new().unwrap();

    // 16 samples, batch_size=4, accum_steps=2 => 2 optimizer steps/epoch => 20 steps = 10 epochs.
    let samples = synthetic_samples(16, 16);
    let source_a = FixedBatchSource::new(samples.clone(), 4, 123, true, false).unwrap();
    let source_b1 = FixedBatchSource::new(samples.clone(), 4, 123, true, false).unwrap();
    let source_b2 = FixedBatchSource::new(samples, 4, 123, true, false).unwrap();

    // Run A: 20 steps straight.
    let mut cfg_a = base_train_config(tmp_a.path().to_path_buf(), 20);
    cfg_a.batch_size = 4;
    cfg_a.accum_steps = 2;
    cfg_a.seed = 123;
    cfg_a.lr = 3e-3;
    cfg_a.warmup_ratio = 0.1;
    let mut hooks_a = TrainHooks::default();
    let (report_a, state_a) = TrainLoop::run(&cfg_a, &source_a, &mut hooks_a).unwrap();
    assert_eq!(report_a.final_step, 20);

    // Run B part 1: 10 steps + checkpoint.
    let mut cfg_b1 = cfg_a.clone();
    cfg_b1.out_dir = tmp_b.path().to_path_buf();
    cfg_b1.enable_checkpointing = true;
    cfg_b1.stop_after_steps = Some(10);
    let mut hooks_b1 = TrainHooks::default();
    let (report_b1, _state_b1) = TrainLoop::run(&cfg_b1, &source_b1, &mut hooks_b1).unwrap();
    assert_eq!(report_b1.final_step, 10);

    // Verify resume dir contains no duplicate of out/<name>.safetensors (upstream #992).
    let resume_dir = report_b1.last_resume_dir.as_ref().unwrap();
    assert!(resume_dir.join("state.json").exists());
    assert!(resume_dir.join("optimizer.safetensors").exists());
    assert!(resume_dir.join("weights.safetensors").exists());
    assert!(!resume_dir.join("test_run.safetensors").exists());

    // Run B part 2: fresh state resumes and finishes steps 11..=20.
    let mut cfg_b2 = cfg_b1.clone();
    cfg_b2.stop_after_steps = None;
    cfg_b2.resume = Some(ResumeSource::Auto);
    let mut hooks_b2 = TrainHooks::default();
    let (report_b2, state_b2) = TrainLoop::run(&cfg_b2, &source_b2, &mut hooks_b2).unwrap();
    assert_eq!(report_b2.final_step, 20);
    assert_eq!(state_b2.optimizer.step_count(), 20);

    let weights_a = varmap_to_cpu_tensors(&state_a.trainable_varmap, DType::F32).unwrap();
    let weights_b = varmap_to_cpu_tensors(&state_b2.trainable_varmap, DType::F32).unwrap();
    assert_eq!(weights_a.len(), weights_b.len());

    for (name, ta) in &weights_a {
        let tb = &weights_b[name];
        let diff: f32 = (ta - tb)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar()
            .unwrap();
        assert!(
            diff < 1e-5,
            "resumed weight '{name}' diverged by {diff} >= 1e-5"
        );
    }
}

/// Test (c): inject NaN into one batch's loss -> step skipped, counter == 1, weights bit-identical
/// across that step, training continues; consecutive skips >= limit aborts cleanly.
#[test]
fn nan_guard_skips_bad_step_preserves_weights_and_continues() {
    let tmp = TempDir::new().unwrap();
    let samples = synthetic_samples(8, 16);
    let source = FixedBatchSource::new(samples.clone(), 8, 99, false, false).unwrap();

    // Stage 1: train 2 clean steps and checkpoint.
    let mut cfg = base_train_config(tmp.path().to_path_buf(), 6);
    cfg.seed = 99;
    cfg.enable_checkpointing = true;
    cfg.stop_after_steps = Some(2);
    let mut hooks = TrainHooks::default();
    let (r1, s1) = TrainLoop::run(&cfg, &source, &mut hooks).unwrap();
    assert_eq!(r1.final_step, 2);
    assert_eq!(r1.skipped_steps, 0);

    let weights_after_2: HashMap<String, Vec<u32>> =
        varmap_to_cpu_tensors(&s1.trainable_varmap, DType::F32)
            .unwrap()
            .into_iter()
            .map(|(k, t)| {
                let bits = t
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                (k, bits)
            })
            .collect();

    // Stage 2: resume for 1 step (step 3) with NaN injected into the loss.
    let mut cfg_nan = cfg.clone();
    cfg_nan.resume = Some(ResumeSource::Auto);
    cfg_nan.stop_after_steps = Some(1);
    let mut hooks_nan = TrainHooks {
        cancel: None,
        loss_hook: Some(Box::new(|step, loss| {
            if step == 3 {
                Ok(Tensor::new(f32::NAN, loss.device())?)
            } else {
                Ok(loss)
            }
        })),
    };
    let (r2, s2) = TrainLoop::run(&cfg_nan, &source, &mut hooks_nan).unwrap();
    assert_eq!(r2.final_step, 3);
    assert_eq!(r2.skipped_steps, 1);
    assert_eq!(r2.consecutive_skipped_steps, 1);
    assert_eq!(s2.optimizer.step_count(), 2, "optimizer must not advance");

    // Verify every weight tensor is bit-identical to before the skipped NaN step.
    for (name, t) in varmap_to_cpu_tensors(&s2.trainable_varmap, DType::F32).unwrap() {
        let bits: Vec<u32> = t
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(
            bits, weights_after_2[&name],
            "weight '{name}' mutated on skipped NaN step"
        );
    }

    // Stage 3: resume for remaining steps 4..=6 with finite losses; training continues cleanly.
    let mut cfg_cont = cfg.clone();
    cfg_cont.resume = Some(ResumeSource::Auto);
    cfg_cont.stop_after_steps = None;
    let mut hooks_cont = TrainHooks::default();
    let (r3, s3) = TrainLoop::run(&cfg_cont, &source, &mut hooks_cont).unwrap();
    assert_eq!(r3.final_step, 6);
    assert_eq!(r3.skipped_steps, 1);
    assert_eq!(r3.consecutive_skipped_steps, 0);
    assert_eq!(s3.optimizer.step_count(), 5);
    assert!(r3.final_loss.unwrap().is_finite());

    // Stage 4: abort after N consecutive non-finite steps.
    let tmp_abort = TempDir::new().unwrap();
    let mut cfg_abort = base_train_config(tmp_abort.path().to_path_buf(), 10);
    cfg_abort.max_consecutive_skips = 3;
    let mut hooks_abort = TrainHooks {
        cancel: None,
        loss_hook: Some(Box::new(|_step, loss| {
            Ok(Tensor::new(f32::INFINITY, loss.device())?)
        })),
    };
    let err = match TrainLoop::run(&cfg_abort, &source, &mut hooks_abort) {
        Ok(_) => panic!("expected TooManySkippedSteps abort"),
        Err(e) => e,
    };
    assert!(matches!(
        err,
        TrainError::TooManySkippedSteps {
            consecutive: 3,
            total: 3
        }
    ));
}

#[test]
fn cooperative_cancel_saves_clean_checkpoint_and_exits() {
    let tmp = TempDir::new().unwrap();
    let samples = synthetic_samples(8, 16);
    let source = FixedBatchSource::new(samples, 8, 7, false, false).unwrap();
    let mut cfg = base_train_config(tmp.path().to_path_buf(), 20);
    cfg.enable_checkpointing = true;

    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_trigger = Arc::clone(&cancel);
    let mut hooks = TrainHooks {
        cancel: Some(cancel),
        loss_hook: Some(Box::new(move |step, loss| {
            if step == 3 {
                cancel_trigger.store(true, Ordering::SeqCst);
            }
            Ok(loss)
        })),
    };
    let (report, _state) = TrainLoop::run(&cfg, &source, &mut hooks).unwrap();
    assert!(report.interrupted);
    assert_eq!(report.final_step, 3);
    assert!(report.last_weights_path.as_ref().unwrap().exists());
    assert!(report
        .last_resume_dir
        .as_ref()
        .unwrap()
        .join("state.json")
        .exists());
}
