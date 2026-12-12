//! CPU tests for true mixed-precision training (`--dtype bf16 --param-dtype f32`).

use std::collections::HashMap;
use std::path::PathBuf;

use candle_core::DType;
use rustral_data::Sample;
use rustral_model::RustralConfig;
use rustral_train::{
    varmap_to_cpu_tensors, DeviceSpec, FixedBatchSource, TrainConfig, TrainDType, TrainHooks,
    TrainLoop, TrainMode, TrainRuntimeOptions,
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
            let ids: Vec<i64> = (0..seq_len)
                .map(|pos| ((i * 7 + pos * 3 + 1) % 60 + 3) as i64)
                .collect();
            Sample {
                labels: ids.clone(),
                input_ids: ids,
            }
        })
        .collect()
}

fn base_config(out_dir: PathBuf, dtype: TrainDType, lr: f64, max_steps: usize) -> TrainConfig {
    TrainConfig {
        mode: TrainMode::Pretrain,
        preset: None,
        model_config: tiny_model_config(),
        lora_config: None,
        out_dir,
        checkpoints_dir: None,
        run_name: "mp_test".to_string(),
        from_weight: None,
        resume: None,
        device: DeviceSpec::Cpu,
        dtype,
        save_dtype: TrainDType::F32,
        epochs: 10,
        max_steps: Some(max_steps),
        stop_after_steps: None,
        batch_size: 4,
        accum_steps: 1,
        lr,
        warmup_ratio: 0.0,
        weight_decay: 0.0,
        grad_clip: 1.0,
        max_consecutive_skips: 5,
        seed: 42,
        log_interval: 10,
        save_interval: 1000,
        max_seq_len: 16,
        enable_checkpointing: false,
    }
}

/// Verifies BF16 mixed-precision forward+backward loss stays within 2% of F32 on the tiny model
/// and keeps all trainable `Var`s in `F32`.
#[test]
fn mixed_precision_bf16_loss_within_2_percent_of_f32() {
    let tmp_f32 = TempDir::new().unwrap();
    let tmp_mp = TempDir::new().unwrap();
    let samples = synthetic_samples(8, 16);
    let src_f32 = FixedBatchSource::new(samples.clone(), 4, 42, false, false).unwrap();
    let src_mp = FixedBatchSource::new(samples, 4, 42, false, false).unwrap();

    let cfg_f32 = base_config(tmp_f32.path().to_path_buf(), TrainDType::F32, 1e-3, 3);
    let cfg_mp = base_config(tmp_mp.path().to_path_buf(), TrainDType::Bf16, 1e-3, 3);
    let opts_mp = TrainRuntimeOptions {
        profile: false,
        param_dtype: TrainDType::F32,
        ..TrainRuntimeOptions::default()
    };

    let (rep_f32, _) = TrainLoop::run(&cfg_f32, &src_f32, &mut TrainHooks::default()).unwrap();
    let (rep_mp, state_mp) =
        TrainLoop::run_with_options(&cfg_mp, &src_mp, &mut TrainHooks::default(), &opts_mp)
            .unwrap();

    let l_f32 = rep_f32.initial_loss.unwrap();
    let l_mp = rep_mp.initial_loss.unwrap();
    let rel_diff = (l_mp - l_f32).abs() / l_f32.abs().max(1e-6);
    assert!(
        rel_diff < 0.02,
        "mixed-precision initial loss {l_mp:.6} diverged from f32 {l_f32:.6} by {:.3}% (>= 2%)",
        rel_diff * 100.0
    );

    let final_f32 = rep_f32.final_loss.unwrap();
    let final_mp = rep_mp.final_loss.unwrap();
    let final_rel = (final_mp - final_f32).abs() / final_f32.abs().max(1e-6);
    assert!(
        final_rel < 0.02,
        "mixed-precision step-3 loss {final_mp:.6} diverged from f32 {final_f32:.6} by {:.3}%",
        final_rel * 100.0
    );

    let vars = state_mp.trainable_varmap.data().lock().unwrap();
    for (name, var) in vars.iter() {
        assert_eq!(
            var.dtype(),
            DType::F32,
            "master parameter '{name}' must remain F32 in mixed precision"
        );
    }
}

/// Verifies that a tiny optimizer update smaller than BF16 ULP (`lr = 1e-6`, where BF16 ULP at
/// `1.0` is `2^-7 = 7.8125e-3`) still moves the `F32` master weights (including `1.0`-initialized
/// norm weights and linear weights), whereas pure BF16 storage rounds those updates to zero.
#[test]
fn mixed_precision_tiny_step_moves_f32_master_weights_below_bf16_ulp() {
    let tmp0 = TempDir::new().unwrap();
    let tmp_mp = TempDir::new().unwrap();
    let tmp_pure = TempDir::new().unwrap();
    let samples = synthetic_samples(4, 16);
    let src0 = FixedBatchSource::new(samples.clone(), 4, 42, false, false).unwrap();
    let src_mp = FixedBatchSource::new(samples.clone(), 4, 42, false, false).unwrap();
    let src_pure = FixedBatchSource::new(samples, 4, 42, false, false).unwrap();

    // Baseline: 1 step with lr = 0.0 gives exact initial seeded weights.
    let cfg_init = base_config(tmp0.path().to_path_buf(), TrainDType::F32, 0.0, 1);
    let (_, state_init) = TrainLoop::run(&cfg_init, &src0, &mut TrainHooks::default()).unwrap();
    let init_w: HashMap<String, Vec<f32>> =
        varmap_to_cpu_tensors(&state_init.trainable_varmap, DType::F32)
            .unwrap()
            .into_iter()
            .map(|(k, t)| (k, t.flatten_all().unwrap().to_vec1::<f32>().unwrap()))
            .collect();

    // True mixed precision: compute bf16, master params f32, tiny lr = 1e-6.
    let cfg_mp = base_config(tmp_mp.path().to_path_buf(), TrainDType::Bf16, 1e-6, 1);
    let opts_mp = TrainRuntimeOptions {
        profile: false,
        param_dtype: TrainDType::F32,
        ..TrainRuntimeOptions::default()
    };
    let (_, state_mp) =
        TrainLoop::run_with_options(&cfg_mp, &src_mp, &mut TrainHooks::default(), &opts_mp)
            .unwrap();
    let mp_w = varmap_to_cpu_tensors(&state_mp.trainable_varmap, DType::F32).unwrap();

    // Pure BF16 storage (legacy mode): compute bf16, params bf16, tiny lr = 1e-6.
    let cfg_pure = base_config(tmp_pure.path().to_path_buf(), TrainDType::Bf16, 1e-6, 1);
    let opts_pure = TrainRuntimeOptions {
        profile: false,
        param_dtype: TrainDType::Bf16,
        ..TrainRuntimeOptions::default()
    };
    let (_, state_pure) =
        TrainLoop::run_with_options(&cfg_pure, &src_pure, &mut TrainHooks::default(), &opts_pure)
            .unwrap();
    let pure_w = varmap_to_cpu_tensors(&state_pure.trainable_varmap, DType::F32).unwrap();

    // Check a linear weight AND a norm weight (initialized at 1.0, bf16 ULP = 7.8125e-3).
    let norm_key = "model.norm.weight";
    let init_norm = &init_w[norm_key];
    let mp_norm = mp_w[norm_key]
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let pure_norm = pure_w[norm_key]
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();

    let mp_norm_max_delta = init_norm
        .iter()
        .zip(mp_norm.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let pure_norm_max_delta = init_norm
        .iter()
        .zip(pure_norm.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);

    assert!(
        mp_norm_max_delta > 1e-8 && mp_norm_max_delta < 1e-4,
        "expected mixed-precision f32 master norm weight to move by ~1e-6, got {mp_norm_max_delta}"
    );
    assert_eq!(
        pure_norm_max_delta, 0.0,
        "pure bf16 norm weight at 1.0 should round a 1e-6 update to 0"
    );

    // Also verify a projection weight (cast via to_dtype in forward) moved in f32 master space.
    let proj_key = "model.layers.0.self_attn.q_proj.weight";
    let init_proj = &init_w[proj_key];
    let mp_proj = mp_w[proj_key]
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let mp_proj_max_delta = init_proj
        .iter()
        .zip(mp_proj.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        mp_proj_max_delta > 1e-8 && mp_proj_max_delta < 1e-4,
        "expected mixed-precision f32 master projection weight to move by ~1e-6, got {mp_proj_max_delta}"
    );
}
