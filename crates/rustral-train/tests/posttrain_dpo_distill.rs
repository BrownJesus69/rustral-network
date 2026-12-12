//! Tests for chunked `token_logprobs`, DPO, and white-box knowledge distillation.

use std::path::PathBuf;

use candle_core::{DType, Device, Module, Tensor, Var, D};
use candle_nn::ops::log_softmax;
use candle_nn::{Linear, VarBuilder, VarMap};
use rustral_data::{DpoSample, Sample, IGNORE_INDEX};
use rustral_model::{RustralConfig, RustralModel};
use rustral_train::{
    chunked_distillation_loss, dpo_loss, reseed_varmap, run_distill, run_dpo, token_logprobs,
    token_logprobs_observed, CountingProjector, DeviceSpec, DistillTrainerConfig, DpoTrainerConfig,
    FixedBatchSource, FixedDpoBatchSource, TrainConfig, TrainDType, TrainHooks, TrainMode,
};
use tempfile::TempDir;

fn tiny_cfg(hidden: usize, layers: usize, vocab: usize) -> RustralConfig {
    let mut cfg = RustralConfig::new(hidden, layers, false);
    cfg.vocab_size = vocab;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = hidden / 4;
    cfg.intermediate_size = hidden * 2;
    cfg.max_position_embeddings = 64;
    cfg
}

fn make_train_config(
    mode: TrainMode,
    cfg: RustralConfig,
    out: PathBuf,
    steps: usize,
) -> TrainConfig {
    TrainConfig {
        mode,
        preset: None,
        model_config: cfg,
        lora_config: None,
        out_dir: out,
        checkpoints_dir: None,
        run_name: format!("test_{mode}"),
        from_weight: None,
        resume: None,
        device: DeviceSpec::Cpu,
        dtype: TrainDType::F32,
        save_dtype: TrainDType::F32,
        epochs: 200,
        max_steps: Some(steps),
        stop_after_steps: None,
        batch_size: 4,
        accum_steps: 1,
        lr: 5e-3,
        warmup_ratio: 0.0,
        weight_decay: 0.0,
        grad_clip: 1.0,
        max_consecutive_skips: 20,
        seed: 42,
        log_interval: 100,
        save_interval: 1000,
        max_seq_len: 16,
        enable_checkpointing: false,
    }
}

#[test]
fn token_logprobs_matches_naive_values_grads_and_bounds_peak_memory() {
    let dev = Device::Cpu;
    let (bsz, seq_len, hidden, vocab, chunk) = (2usize, 37usize, 16usize, 64usize, 7usize);

    let h_vals: Vec<f32> = (0..bsz * seq_len * hidden)
        .map(|i| ((i as f32 * 0.13).sin()) * 0.5)
        .collect();
    let w_vals: Vec<f32> = (0..vocab * hidden)
        .map(|i| ((i as f32 * 0.07).cos()) * 0.3)
        .collect();
    let label_vals: Vec<i64> = (0..bsz * seq_len)
        .map(|i| ((i * 11 + 3) % vocab) as i64)
        .collect();

    let h_var_naive =
        Var::from_tensor(&Tensor::from_vec(h_vals.clone(), (bsz, seq_len, hidden), &dev).unwrap())
            .unwrap();
    let w_var_naive =
        Var::from_tensor(&Tensor::from_vec(w_vals.clone(), (vocab, hidden), &dev).unwrap())
            .unwrap();
    let h_var_chunk =
        Var::from_tensor(&Tensor::from_vec(h_vals, (bsz, seq_len, hidden), &dev).unwrap()).unwrap();
    let w_var_chunk =
        Var::from_tensor(&Tensor::from_vec(w_vals, (vocab, hidden), &dev).unwrap()).unwrap();
    let labels = Tensor::from_vec(label_vals, (bsz, seq_len), &dev).unwrap();

    // Naive full [B, T, V] reference.
    let head_naive = Linear::new(w_var_naive.as_tensor().clone(), None);
    let logits_full = head_naive.forward(h_var_naive.as_tensor()).unwrap();
    let lp_full = log_softmax(&logits_full, D::Minus1).unwrap();
    let idx = labels.to_dtype(DType::U32).unwrap().unsqueeze(2).unwrap();
    let naive = lp_full.gather(&idx, 2).unwrap().squeeze(2).unwrap();

    // Chunked with CountingProjector + peak intermediate observer.
    let head_chunk = Linear::new(w_var_chunk.as_tensor().clone(), None);
    let counter = CountingProjector::new(&head_chunk);
    let mut peak_elems = 0usize;
    let chunked = token_logprobs_observed(
        h_var_chunk.as_tensor(),
        Some(&counter),
        &labels,
        chunk,
        &mut peak_elems,
    )
    .unwrap();

    // Forward numerical parity within 1e-5.
    let max_diff: f32 = (&naive - &chunked)
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar()
        .unwrap();
    assert!(max_diff < 1e-5, "forward max_diff={max_diff}");

    // Memory bound: largest intermediate tensor element count <= B * chunk * V (< B * T * V).
    let bound = bsz * chunk * vocab;
    let full_size = bsz * seq_len * vocab;
    assert!(
        counter.max_elems() <= bound,
        "projector peak {} > {bound}",
        counter.max_elems()
    );
    assert!(
        peak_elems <= bound,
        "intermediate peak {peak_elems} > {bound}"
    );
    assert!(peak_elems < full_size);
    assert_eq!(counter.call_count(), seq_len.div_ceil(chunk));

    // Also test lm_head = None (precomputed logits path).
    let chunked_from_logits = token_logprobs(&logits_full, None, &labels, chunk).unwrap();
    let logits_diff: f32 = (&naive - &chunked_from_logits)
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar()
        .unwrap();
    assert!(logits_diff < 1e-5, "logits path max_diff={logits_diff}");

    // Backward parity on both hidden and lm_head.weight within 1e-5.
    let g_naive = naive.sum_all().unwrap().backward().unwrap();
    let g_chunk = chunked.sum_all().unwrap().backward().unwrap();
    let dh_diff: f32 = (g_naive.get(h_var_naive.as_tensor()).unwrap()
        - g_chunk.get(h_var_chunk.as_tensor()).unwrap())
    .unwrap()
    .abs()
    .unwrap()
    .flatten_all()
    .unwrap()
    .max(0)
    .unwrap()
    .to_scalar()
    .unwrap();
    let dw_diff: f32 = (g_naive.get(w_var_naive.as_tensor()).unwrap()
        - g_chunk.get(w_var_chunk.as_tensor()).unwrap())
    .unwrap()
    .abs()
    .unwrap()
    .flatten_all()
    .unwrap()
    .max(0)
    .unwrap()
    .to_scalar()
    .unwrap();
    assert!(dh_diff < 1e-5, "d_hidden max_diff={dh_diff}");
    assert!(dw_diff < 1e-5, "d_weight max_diff={dw_diff}");
}

#[test]
fn dpo_loss_at_policy_equals_reference_is_ln2_with_nonzero_grad() {
    let dev = Device::Cpu;
    let vals = vec![
        -1.2_f32, -0.8, -0.5, -0.3, // chosen 0
        -2.0, -0.4, -0.9, -0.1, // chosen 1
        -1.5, -1.1, -0.6, -0.7, // rejected 0
        -0.9, -1.3, -0.2, -0.4, // rejected 1
    ];
    let pol_var = Var::from_tensor(&Tensor::from_vec(vals.clone(), (4, 4), &dev).unwrap()).unwrap();
    let ref_lp = Tensor::from_vec(vals, (4, 4), &dev).unwrap();
    let mask = Tensor::from_vec(
        vec![
            0.0_f32, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0,
        ],
        (4, 4),
        &dev,
    )
    .unwrap();

    let out = dpo_loss(&ref_lp, pol_var.as_tensor(), &mask, 0.1).unwrap();
    let loss_val: f32 = out.loss.to_scalar().unwrap();
    let expected = 2.0_f64.ln() as f32;
    assert!(
        (loss_val - expected).abs() < 1e-6,
        "expected ln(2)={expected}, got {loss_val}"
    );
    assert!(out.chosen_margin.abs() < 1e-6);

    // Gradient at z == 0 must be non-zero (-0.5 * beta / half on chosen, +0.5 * beta / half on rejected).
    let grads = out.loss.backward().unwrap();
    let g = grads
        .get(pol_var.as_tensor())
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    assert!((g[0][2] - (-0.025)).abs() < 1e-5, "got {}", g[0][2]);
    assert!((g[2][2] - 0.025).abs() < 1e-5, "got {}", g[2][2]);
    assert_eq!(g[0][0], 0.0);
}

#[test]
fn dpo_training_30_steps_decreases_loss_and_increases_margin() {
    let tmp = TempDir::new().unwrap();
    let cfg = tiny_cfg(32, 1, 64);
    let samples: Vec<DpoSample> = (0..4)
        .map(|i| {
            let p0 = (3 + i) as i64;
            let p1 = (8 + i) as i64;
            DpoSample {
                x_chosen: vec![p0, p1, 15, 16, 17, 18],
                y_chosen: vec![p1, 15, 16, 17, 18, 2],
                mask_chosen: vec![0, 1, 1, 1, 1, 1],
                x_rejected: vec![p0, p1, 40, 41, 42, 43],
                y_rejected: vec![p1, 40, 41, 42, 43, 2],
                mask_rejected: vec![0, 1, 1, 1, 1, 1],
            }
        })
        .collect();
    let source = FixedDpoBatchSource::new(samples, 4, 42, false, false).unwrap();
    let mut train_cfg = make_train_config(TrainMode::Dpo, cfg, tmp.path().to_path_buf(), 30);
    train_cfg.lr = 1e-2;
    let dpo_cfg = DpoTrainerConfig {
        beta: 0.1,
        chunk_size: 4,
        ref_weight: None,
        ref_cache_dtype: Some(TrainDType::Bf16),
    };
    let mut hooks = TrainHooks::default();
    let (report, _state, margins) = run_dpo(&train_cfg, dpo_cfg, &source, &mut hooks).unwrap();

    assert_eq!(report.final_step, 30);
    let init_loss = report.initial_loss.unwrap();
    let final_loss = report.final_loss.unwrap();
    assert!(
        final_loss < init_loss,
        "DPO loss must decrease: init={init_loss}, final={final_loss}"
    );
    let first_margin = *margins.first().unwrap();
    let last_margin = *margins.last().unwrap();
    assert!(
        last_margin > first_margin + 0.5,
        "DPO margin must increase: first={first_margin}, last={last_margin}"
    );
}

#[test]
fn distillation_kl_zero_when_equal_and_empty_supervision_is_finite_zero() {
    let dev = Device::Cpu;
    let cfg = tiny_cfg(32, 1, 64);
    let vm = VarMap::new();
    let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
    let model = RustralModel::new(&cfg, vb).unwrap();
    reseed_varmap(&vm, 7).unwrap();

    let input_ids = Tensor::new(&[[1_i64, 5, 9, 13, 17, 21]], &dev).unwrap();
    let labels = Tensor::new(&[[-100_i64, -100, 9, 13, 17, 21]], &dev).unwrap();
    let h = model
        .forward_hidden(&input_ids, None, None, false)
        .unwrap()
        .hidden;

    let out = chunked_distillation_loss(
        &h,
        model.lm_head(),
        &h.detach(),
        model.lm_head(),
        &labels,
        0.5,
        1.5,
        3,
    )
    .unwrap();
    assert_eq!(out.valid_tokens, 4);
    assert!(
        out.kl_loss.abs() < 1e-6,
        "expected KL == 0, got {}",
        out.kl_loss
    );
    assert!(out.ce_loss > 0.0 && out.ce_loss.is_finite());

    // Empty supervision batch (all labels -100) must produce finite 0.0 loss & zero finite grads.
    let empty_labels = Tensor::new(&[[IGNORE_INDEX; 6]], &dev).unwrap();
    let h_train = model
        .forward_hidden(&input_ids, None, None, true)
        .unwrap()
        .hidden;
    let empty_out = chunked_distillation_loss(
        &h_train,
        model.lm_head(),
        &h.detach(),
        model.lm_head(),
        &empty_labels,
        0.5,
        1.5,
        3,
    )
    .unwrap();
    assert_eq!(empty_out.valid_tokens, 0);
    let val: f32 = empty_out.total_loss.to_scalar().unwrap();
    assert_eq!(val, 0.0);
    assert!(val.is_finite());
    let grads = empty_out.total_loss.backward().unwrap();
    let data = vm.data().lock().unwrap();
    for var in data.values() {
        if let Some(g) = grads.get(var.as_tensor()) {
            let max_g: f32 = g
                .abs()
                .unwrap()
                .flatten_all()
                .unwrap()
                .max(0)
                .unwrap()
                .to_scalar()
                .unwrap();
            assert!(max_g.is_finite() && max_g == 0.0);
        }
    }
}

#[test]
fn distillation_with_larger_teacher_decreases_loss() {
    let tmp = TempDir::new().unwrap();
    let student_cfg = tiny_cfg(32, 1, 64);
    let teacher_cfg = tiny_cfg(48, 2, 64);

    let samples: Vec<Sample> = (0..4)
        .map(|i| {
            let ids = vec![1, (4 + i) as i64, 10, 14, 18, 22, 26, 2];
            let labels = vec![IGNORE_INDEX, IGNORE_INDEX, 10, 14, 18, 22, 26, 2];
            Sample {
                input_ids: ids,
                labels,
            }
        })
        .collect();
    let source = FixedBatchSource::new(samples, 4, 42, false, false).unwrap();
    let train_cfg = make_train_config(
        TrainMode::Distill,
        student_cfg,
        tmp.path().to_path_buf(),
        15,
    );
    let mut distill_cfg = DistillTrainerConfig::new(teacher_cfg);
    distill_cfg.chunk_size = 4;

    let mut hooks = TrainHooks::default();
    let (report, _state, comps) =
        run_distill(&train_cfg, distill_cfg, &source, &mut hooks).unwrap();
    assert_eq!(report.final_step, 15);
    assert!(report.final_loss.unwrap() < report.initial_loss.unwrap());
    assert!(comps.last().unwrap().1.is_finite());
}
