//! Criterion benchmarks for `rustral-model` (CPU, F32).
//!
//! Covers:
//! 1. Prefill forward (default config: H=768, L=8, heads=8/4, vocab=6400, dense, B=4 x T=340).
//! 2. Autoregressive decode of 64 tokens with KV cache from a 32-token prompt (tokens/s).
//! 3. MoE forward (4 experts, top-1): sorted-dispatch vs naive per-expert-loop baseline.
//! 4. Training step forward + backward (default config, B=4 x T=128).

use std::collections::HashMap;
use std::time::Duration;

use candle_core::{DType, Device, Module, Tensor, D};
use candle_nn::{ops::softmax, VarBuilder, VarMap};
use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use rustral_model::{
    causal_lm_loss, generate, GenerationConfig, MoeFeedForward, RustralConfig, RustralModel,
};

fn deterministic_ids(batch: usize, seq_len: usize, vocab_size: usize, device: &Device) -> Tensor {
    let mut data = Vec::with_capacity(batch * seq_len);
    for b in 0..batch {
        for t in 0..seq_len {
            let tok = ((b * 997 + t * 31 + 7) % vocab_size) as i64;
            data.push(tok);
        }
    }
    Tensor::from_vec(data, (batch, seq_len), device).unwrap()
}

/// Builds a randomly initialized inference model whose weights are detached (non-Var) tensors,
/// matching real inference checkpoints loaded from safetensors.
fn build_inference_model(cfg: &RustralConfig, device: &Device) -> RustralModel {
    let varmap = VarMap::new();
    let init_vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
    let _init = RustralModel::new(cfg, init_vb).unwrap();

    let tensors: HashMap<String, Tensor> = {
        let guard = varmap.data().lock().unwrap();
        guard
            .iter()
            .map(|(k, v)| (k.clone(), v.as_tensor().detach()))
            .collect()
    };
    let vb = VarBuilder::from_tensors(tensors, DType::F32, device);
    RustralModel::new(cfg, vb).unwrap()
}

/// Builds a randomly initialized inference MoE layer with detached weights.
fn build_inference_moe(cfg: &RustralConfig, device: &Device) -> MoeFeedForward {
    let varmap = VarMap::new();
    let init_vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
    let _init = MoeFeedForward::load(cfg, init_vb).unwrap();

    let tensors: HashMap<String, Tensor> = {
        let guard = varmap.data().lock().unwrap();
        guard
            .iter()
            .map(|(k, v)| (k.clone(), v.as_tensor().detach()))
            .collect()
    };
    let vb = VarBuilder::from_tensors(tensors, DType::F32, device);
    MoeFeedForward::load(cfg, vb).unwrap()
}

/// Naive per-expert-loop baseline (mirrors the unoptimized upstream per-expert mask/gather loop).
fn naive_moe_per_expert_loop(moe: &MoeFeedForward, x: &Tensor) -> Tensor {
    let (bsz, seq_len, hidden_dim) = x.dims3().unwrap();
    let n_tokens = bsz * seq_len;
    let device = x.device();
    let x_flat = x.reshape((n_tokens, hidden_dim)).unwrap();

    let scores = softmax(&moe.gate().forward(&x_flat).unwrap(), D::Minus1).unwrap();
    let top1_idx = scores.argmax(D::Minus1).unwrap();

    let mut y = Tensor::zeros((n_tokens, hidden_dim), x_flat.dtype(), device).unwrap();
    for (expert_idx, expert) in moe.experts().iter().enumerate() {
        // Per-expert sync and mask scan (mirrors upstream `(flat_topk_idx == i).any()` + `.nonzero()`).
        let idx_vec = top1_idx.to_vec1::<u32>().unwrap();
        let selected: Vec<u32> = idx_vec
            .iter()
            .enumerate()
            .filter_map(|(tok, &e)| (e as usize == expert_idx).then_some(tok as u32))
            .collect();
        let sel_len = selected.len();
        if sel_len == 0 {
            continue;
        }
        let sel_tensor = Tensor::from_vec(selected, sel_len, device).unwrap();
        let expert_in = x_flat.index_select(&sel_tensor, 0).unwrap();
        let expert_out = expert.forward(&expert_in).unwrap();
        y = y.index_add(&sel_tensor, &expert_out, 0).unwrap();
    }
    y.reshape((bsz, seq_len, hidden_dim)).unwrap()
}

fn bench_prefill(c: &mut Criterion) {
    let device = Device::Cpu;
    let cfg = RustralConfig::default();
    let model = build_inference_model(&cfg, &device);
    let input_ids = deterministic_ids(4, 340, cfg.vocab_size, &device);

    let mut group = c.benchmark_group("prefill_forward");
    group.sample_size(10);
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(8));
    group.throughput(Throughput::Elements(4 * 340));

    group.bench_function("dense_b4_s340", |b| {
        b.iter(|| {
            let out = model
                .forward(black_box(&input_ids), None, None, false)
                .unwrap();
            black_box(out.logits)
        });
    });
    group.finish();
}

fn bench_decode(c: &mut Criterion) {
    let device = Device::Cpu;
    let cfg = RustralConfig::default();
    let model = build_inference_model(&cfg, &device);
    let prompt = deterministic_ids(1, 32, cfg.vocab_size, &device);
    let gen_cfg = GenerationConfig {
        max_new_tokens: 64,
        do_sample: false,
        eos_token_id: None,
        ..GenerationConfig::default()
    };

    let mut group = c.benchmark_group("decode_kv_cache");
    group.sample_size(10);
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(8));
    group.throughput(Throughput::Elements(64));

    group.bench_function("dense_prompt32_gen64", |b| {
        b.iter(|| {
            let seqs = generate(&model, black_box(&prompt), &gen_cfg).unwrap();
            black_box(seqs)
        });
    });
    group.finish();
}

fn bench_moe(c: &mut Criterion) {
    let device = Device::Cpu;
    let cfg = RustralConfig::new(768, 1, true);
    let moe = build_inference_moe(&cfg, &device);
    let x = Tensor::randn(0.0_f32, 1.0_f32, (4, 128, cfg.hidden_size), &device).unwrap();

    let mut group = c.benchmark_group("moe_forward_4exp_top1");
    group.sample_size(15);
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(6));
    group.throughput(Throughput::Elements(4 * 128));

    group.bench_function("sorted_dispatch", |b| {
        b.iter(|| {
            let (out, _aux) = moe.forward(black_box(&x), false).unwrap();
            black_box(out)
        });
    });

    group.bench_function("naive_per_expert_loop", |b| {
        b.iter(|| {
            let out = naive_moe_per_expert_loop(&moe, black_box(&x));
            black_box(out)
        });
    });
    group.finish();
}

fn bench_train_step(c: &mut Criterion) {
    let device = Device::Cpu;
    let cfg = RustralConfig::default();
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = RustralModel::new(&cfg, vb).unwrap();
    let input_ids = deterministic_ids(4, 128, cfg.vocab_size, &device);

    let mut group = c.benchmark_group("train_step_fwd_bwd");
    group.sample_size(10);
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(10));
    group.throughput(Throughput::Elements(4 * 128));

    group.bench_function("dense_b4_s128", |b| {
        b.iter(|| {
            let out = model
                .forward(black_box(&input_ids), None, None, true)
                .unwrap();
            let loss = causal_lm_loss(&out.logits, &input_ids).unwrap();
            let grads = loss.backward().unwrap();
            black_box((loss, grads))
        });
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_prefill,
    bench_decode,
    bench_moe,
    bench_train_step
);
criterion_main!(benches);
