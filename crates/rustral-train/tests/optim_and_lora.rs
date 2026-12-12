//! Unit & integration tests for AdamW, `get_lr`, LoRA, device resolution, and run summaries.

use std::collections::HashMap;

use approx::assert_abs_diff_eq;
use candle_core::{DType, Device, Tensor, Var};
use candle_nn::{VarBuilder, VarMap};
use rustral_model::{
    apply_lora, causal_lm_loss, load_lora, merge_lora, save_lora, LoraConfig, RustralConfig,
    RustralModel,
};
use rustral_train::{
    compute_param_counts, get_lr, resolve_device, AdamW, AdamWConfig, DeviceSpec, Preset,
    RunSummary, TrainDType, TrainError, TrainMode,
};
use tempfile::TempDir;

fn tiny_config() -> RustralConfig {
    let mut cfg = RustralConfig::new(32, 2, false);
    cfg.vocab_size = 64;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 8;
    cfg.intermediate_size = 64;
    cfg.max_position_embeddings = 64;
    cfg
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    let a = a.to_dtype(DType::F32).unwrap();
    let b = b.to_dtype(DType::F32).unwrap();
    (&a - &b)
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap()
}

/// Test (d): AdamW matches a hand-computed 3-step reference on a 2-element parameter within 1e-7.
#[test]
fn adamw_matches_hand_computed_three_step_reference() {
    let device = Device::Cpu;
    let init = [0.5_f64, -0.75_f64];
    let step_grads = [
        [0.4_f64, -0.8_f64],
        [-0.2_f64, 0.5_f64],
        [0.1_f64, -0.3_f64],
    ];
    let lr = 0.05_f64;
    let beta1 = 0.9_f64;
    let beta2 = 0.999_f64;
    let eps = 1e-8_f64;
    let wd = 0.01_f64;

    // Hand-computed f64 reference for decoupled AdamW.
    let mut ref_p = init;
    let mut ref_m = [0.0_f64; 2];
    let mut ref_v = [0.0_f64; 2];
    for (t_idx, g) in step_grads.iter().enumerate() {
        let t = (t_idx + 1) as i32;
        let bc1 = 1.0 - beta1.powi(t);
        let bc2 = 1.0 - beta2.powi(t);
        for j in 0..2 {
            ref_m[j] = beta1 * ref_m[j] + (1.0 - beta1) * g[j];
            ref_v[j] = beta2 * ref_v[j] + (1.0 - beta2) * g[j] * g[j];
            let m_hat = ref_m[j] / bc1;
            let v_hat = ref_v[j] / bc2;
            ref_p[j] = ref_p[j] * (1.0 - lr * wd) - lr * m_hat / (v_hat.sqrt() + eps);
        }
    }

    // Run Rustral AdamW for the same 3 steps.
    let var = Var::new(&[init[0] as f32, init[1] as f32], &device).unwrap();
    let cfg = AdamWConfig {
        lr,
        beta1,
        beta2,
        eps,
        weight_decay: wd,
    };
    let mut opt = AdamW::new(vec![("w".to_string(), var.clone())], cfg).unwrap();

    for g in &step_grads {
        let mut grad_map = HashMap::new();
        grad_map.insert(
            "w".to_string(),
            Tensor::new(&[g[0] as f32, g[1] as f32], &device).unwrap(),
        );
        opt.step_grads(&grad_map).unwrap();
    }

    assert_eq!(opt.step_count(), 3);
    let actual = var.as_tensor().to_vec1::<f32>().unwrap();
    for j in 0..2 {
        let diff = (actual[j] as f64 - ref_p[j]).abs();
        assert!(
            diff < 1e-7,
            "param[{j}] mismatch: actual={}, expected={}, diff={diff}",
            actual[j],
            ref_p[j]
        );
    }

    // Also verify export/import state roundtrip preserves exact next-step updates.
    let (exported_step, exported_tensors) = opt.export_state().unwrap();
    let var_clone = Var::from_tensor(var.as_tensor()).unwrap();
    let mut opt_restored = AdamW::new(vec![("w".to_string(), var_clone.clone())], cfg).unwrap();
    opt_restored
        .import_state(exported_step, &exported_tensors)
        .unwrap();

    let mut g4 = HashMap::new();
    g4.insert(
        "w".to_string(),
        Tensor::new(&[0.25_f32, -0.15_f32], &device).unwrap(),
    );
    opt.step_grads(&g4).unwrap();
    opt_restored.step_grads(&g4).unwrap();
    assert_eq!(
        var.as_tensor().to_vec1::<f32>().unwrap(),
        var_clone.as_tensor().to_vec1::<f32>().unwrap()
    );
}

/// Test (f): `get_lr` matches reference values at steps 0, warmup end, mid, and final.
#[test]
fn get_lr_matches_reference_values() {
    let lr = 5e-4_f64;
    let total = 100usize;
    let warmup_ratio = 0.1_f64; // warmup = 10

    // Step 0 (with warmup): 0.0
    assert_abs_diff_eq!(get_lr(0, total, lr, warmup_ratio), 0.0, epsilon = 1e-12);
    // Warmup mid (step 5): 0.5 * lr
    assert_abs_diff_eq!(
        get_lr(5, total, lr, warmup_ratio),
        0.5 * lr,
        epsilon = 1e-12
    );
    // Warmup end (step 10): 1.0 * lr
    assert_abs_diff_eq!(get_lr(10, total, lr, warmup_ratio), lr, epsilon = 1e-12);
    // Cosine midpoint (step 55 = 10 + 90/2): lr * (0.1 + 0.45 * (1 + cos(pi/2))) = 0.55 * lr
    assert_abs_diff_eq!(
        get_lr(55, total, lr, warmup_ratio),
        0.55 * lr,
        epsilon = 1e-12
    );
    // Final step (step 100): lr * (0.1 + 0.45 * (1 + cos(pi))) = 0.1 * lr
    assert_abs_diff_eq!(
        get_lr(100, total, lr, warmup_ratio),
        0.1 * lr,
        epsilon = 1e-12
    );

    // Without warmup: step 0 = lr, mid (50) = 0.55 * lr, final (100) = 0.1 * lr.
    assert_abs_diff_eq!(get_lr(0, total, lr, 0.0), lr, epsilon = 1e-12);
    assert_abs_diff_eq!(get_lr(50, total, lr, 0.0), 0.55 * lr, epsilon = 1e-12);
    assert_abs_diff_eq!(get_lr(100, total, lr, 0.0), 0.1 * lr, epsilon = 1e-12);
}

/// Test (e): LoRA init identity, isolated optimizer step (base bit-identical), save/load, and
/// merge-then-forward parity within 1e-5.
#[test]
fn lora_init_identity_isolated_step_and_merge_parity() {
    let device = Device::Cpu;
    let cfg = tiny_config();

    let base_varmap = VarMap::new();
    let base_vb = VarBuilder::from_varmap(&base_varmap, DType::F32, &device);
    let mut model = RustralModel::new(&cfg, base_vb).unwrap();
    rustral_train::reseed_varmap(&base_varmap, 77).unwrap();

    let input_ids = Tensor::new(
        &[
            [1_i64, 5, 9, 13, 17, 21, 25, 29],
            [2, 6, 10, 14, 18, 22, 26, 30],
        ],
        &device,
    )
    .unwrap();
    let base_logits = model.forward(&input_ids, None, None, false).unwrap().logits;

    // Snapshot base weights bit-for-bit before attaching LoRA.
    let base_bits_before: HashMap<String, Vec<u32>> = {
        let data = base_varmap.data().lock().unwrap();
        data.iter()
            .map(|(k, v)| {
                let vals = v
                    .as_tensor()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                (k.clone(), vals.into_iter().map(f32::to_bits).collect())
            })
            .collect()
    };

    // Attach LoRA (rank=4, alpha=8 => scaling=2.0) to square linears (q_proj + o_proj per layer = 4).
    let lora_cfg = LoraConfig::new(4, Some(8.0));
    let lora_varmap = VarMap::new();
    let adapted = apply_lora(&mut model, &lora_cfg, &lora_varmap, DType::F32).unwrap();
    assert_eq!(adapted, 4, "expected q_proj and o_proj on 2 layers");

    // 1. At init, B == 0 so LoRA output equals base output bit-for-bit.
    let lora_init_logits = model.forward(&input_ids, None, None, false).unwrap().logits;
    assert_eq!(
        max_abs_diff(&base_logits, &lora_init_logits),
        0.0,
        "zero-initialized LoRA B must match base output exactly"
    );

    // Snapshot LoRA A/B before step.
    let lora_before: HashMap<String, Vec<f32>> = {
        let data = lora_varmap.data().lock().unwrap();
        assert_eq!(data.len(), 8);
        data.iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    v.as_tensor()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap(),
                )
            })
            .collect()
    };

    // 2. Run one optimizer step on LoRA parameters ONLY.
    let mut opt = AdamW::from_varmap(
        &lora_varmap,
        AdamWConfig {
            lr: 1e-2,
            weight_decay: 0.01,
            ..AdamWConfig::default()
        },
    )
    .unwrap();
    let out = model.forward(&input_ids, None, None, true).unwrap();
    let loss = causal_lm_loss(&out.logits, &input_ids).unwrap();
    let grads = loss.backward().unwrap();
    opt.step(&grads).unwrap();

    // Base weights must be bit-identical.
    {
        let data = base_varmap.data().lock().unwrap();
        for (name, var) in data.iter() {
            let bits_after: Vec<u32> = var
                .as_tensor()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(
                bits_after, base_bits_before[name],
                "base weight '{name}' changed during LoRA step"
            );
        }
    }

    // LoRA weights must have changed (both B via gradient and A via weight decay, and after a
    // second step A also receives nonzero gradient).
    {
        let data = lora_varmap.data().lock().unwrap();
        let mut b_changed = 0usize;
        let mut a_changed = 0usize;
        for (name, var) in data.iter() {
            let after = var
                .as_tensor()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let diff: f32 = after
                .iter()
                .zip(lora_before[name].iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max);
            if name.ends_with(".B.weight") && diff > 0.0 {
                b_changed += 1;
            }
            if name.ends_with(".A.weight") && diff > 0.0 {
                a_changed += 1;
            }
        }
        assert_eq!(b_changed, 4, "all LoRA B weights must change on step 1");
        assert_eq!(a_changed, 4, "all LoRA A weights must change on step 1");
    }

    // Run a second step so both A and B accumulate non-trivial low-rank deltas.
    let out2 = model.forward(&input_ids, None, None, true).unwrap();
    let loss2 = causal_lm_loss(&out2.logits, &input_ids).unwrap();
    let grads2 = loss2.backward().unwrap();
    opt.step(&grads2).unwrap();

    let lora_logits_after = model.forward(&input_ids, None, None, false).unwrap().logits;
    assert!(
        max_abs_diff(&base_logits, &lora_logits_after) > 1e-4,
        "LoRA logits should diverge from base after training steps"
    );

    // 3. Save LoRA, load into a fresh base model, and also merge into plain weights.
    let tmp = TempDir::new().unwrap();
    let lora_path = tmp.path().join("adapter.safetensors");
    save_lora(&model, &lora_path).unwrap();

    let base_tensors: HashMap<String, Tensor> = {
        let data = base_varmap.data().lock().unwrap();
        data.iter()
            .map(|(k, v)| (k.clone(), v.as_tensor().detach()))
            .collect()
    };

    // Reload LoRA into a fresh model via `load_lora` and verify exact parity.
    let mut reloaded_model = RustralModel::new(
        &cfg,
        VarBuilder::from_tensors(base_tensors.clone(), DType::F32, &device),
    )
    .unwrap();
    let reload_varmap = VarMap::new();
    let loaded_n = load_lora(&mut reloaded_model, &lora_path, &reload_varmap, DType::F32).unwrap();
    assert_eq!(loaded_n, 4);
    let reloaded_logits = reloaded_model
        .forward(&input_ids, None, None, false)
        .unwrap()
        .logits;
    assert!(max_abs_diff(&lora_logits_after, &reloaded_logits) < 1e-6);

    // Merge LoRA into plain weights and verify merged forward == LoRA forward within 1e-5.
    let lora_tensors = candle_core::safetensors::load(&lora_path, &device).unwrap();
    let merged_tensors = merge_lora(&base_tensors, &lora_tensors).unwrap();
    assert!(
        merged_tensors.keys().all(|k| !k.contains(".lora.")),
        "merged weights must contain no .lora. keys"
    );
    let merged_model = RustralModel::new(
        &cfg,
        VarBuilder::from_tensors(merged_tensors, DType::F32, &device),
    )
    .unwrap();
    let merged_logits = merged_model
        .forward(&input_ids, None, None, false)
        .unwrap()
        .logits;
    let merge_diff = max_abs_diff(&lora_logits_after, &merged_logits);
    assert!(
        merge_diff < 1e-5,
        "merged forward vs LoRA forward max diff {merge_diff} >= 1e-5"
    );
}

#[test]
fn device_resolution_and_summary_cover_errors_and_moe_params() {
    // Explicit CUDA/Metal without compiled features must return a clear UnsupportedDevice error.
    let cuda_err = resolve_device(DeviceSpec::Cuda(0), TrainDType::F32).unwrap_err();
    assert!(matches!(cuda_err, TrainError::UnsupportedDevice(_)));
    let metal_err = resolve_device(DeviceSpec::Metal, TrainDType::F32).unwrap_err();
    assert!(matches!(metal_err, TrainError::UnsupportedDevice(_)));

    // CPU + F32 always resolves cleanly.
    let resolved = resolve_device(DeviceSpec::Auto, TrainDType::F32).unwrap();
    assert_eq!(resolved.device_label, "cpu");

    // MoE active param count must be strictly smaller than total param count.
    let mut moe_cfg = tiny_config();
    moe_cfg.use_moe = true;
    moe_cfg.num_experts = 4;
    moe_cfg.num_experts_per_tok = 1;
    let counts = compute_param_counts(&moe_cfg, 1000);
    assert!(counts.active < counts.total);

    let summary = RunSummary {
        mode: TrainMode::Pretrain,
        preset: Some(Preset::Tiny),
        params: counts,
        use_moe: true,
        tokens_per_opt_step: 1024,
        total_steps: 100,
        epochs: 2,
        max_seq_len: 128,
        dtype: TrainDType::F32,
        device: "cpu".to_string(),
    };
    let table = summary.format_table();
    assert!(table.contains("active"));
    assert!(table.contains("tiny"));
}
