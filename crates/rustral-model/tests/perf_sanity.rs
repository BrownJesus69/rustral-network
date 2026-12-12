//! Regression tests for KV-cache decoding parity and preallocated capacity-doubling growth.

use std::collections::HashMap;

use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};
use rustral_model::{generate, GenerationConfig, RustralConfig, RustralModel};

fn small_config() -> RustralConfig {
    let mut cfg = RustralConfig::new(64, 2, false);
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 16;
    cfg.intermediate_size = 128;
    cfg.vocab_size = 128;
    cfg.max_position_embeddings = 256;
    cfg
}

/// Builds an inference model with detached (non-Var) weights so all fused inference paths execute.
fn build_detached_model(cfg: &RustralConfig, device: &Device) -> RustralModel {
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

fn deterministic_prompt(batch: usize, len: usize, vocab_size: usize, device: &Device) -> Tensor {
    let mut data = Vec::with_capacity(batch * len);
    for b in 0..batch {
        for t in 0..len {
            data.push(((b * 37 + t * 13 + 3) % vocab_size) as i64);
        }
    }
    Tensor::from_vec(data, (batch, len), device).unwrap()
}

fn argmax_last_logits(logits: &Tensor) -> Vec<u32> {
    let (_b, seq_len, _v) = logits.dims3().unwrap();
    let last = logits
        .narrow(1, seq_len - 1, 1)
        .unwrap()
        .squeeze(1)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    last.into_iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(idx, _)| idx as u32)
                .unwrap()
        })
        .collect()
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    let a = a.to_dtype(DType::F32).unwrap();
    let b = b.to_dtype(DType::F32).unwrap();
    assert_eq!(a.dims(), b.dims());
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

fn decode_no_cache_greedy(
    model: &RustralModel,
    prompt: &Tensor,
    max_new_tokens: usize,
) -> Vec<Vec<u32>> {
    let device = model.device();
    let mut seqs: Vec<Vec<u32>> = prompt
        .to_dtype(DType::I64)
        .unwrap()
        .to_vec2::<i64>()
        .unwrap()
        .into_iter()
        .map(|row| row.into_iter().map(|t| t as u32).collect())
        .collect();
    let bsz = seqs.len();

    for _ in 0..max_new_tokens {
        let cur_len = seqs[0].len();
        let flat: Vec<i64> = seqs.iter().flatten().map(|&t| t as i64).collect();
        let ids = Tensor::from_vec(flat, (bsz, cur_len), device).unwrap();
        let out = model.forward(&ids, None, None, false).unwrap();
        let next_toks = argmax_last_logits(&out.logits);
        for (row, tok) in seqs.iter_mut().zip(next_toks) {
            row.push(tok);
        }
    }
    seqs
}

#[test]
fn decode_32_tokens_with_kv_cache_matches_no_cache() {
    let device = Device::Cpu;
    let cfg = small_config();
    let model = build_detached_model(&cfg, &device);
    let prompt = deterministic_prompt(1, 5, cfg.vocab_size, &device);

    let gen_cfg = GenerationConfig {
        max_new_tokens: 32,
        do_sample: false,
        eos_token_id: None,
        ..GenerationConfig::default()
    };
    let cached_seqs = generate(&model, &prompt, &gen_cfg).unwrap();
    let uncached_seqs = decode_no_cache_greedy(&model, &prompt, 32);

    assert_eq!(cached_seqs[0].len(), 5 + 32);
    assert_eq!(
        cached_seqs, uncached_seqs,
        "KV-cached 32-token decode diverged from no-cache decode"
    );
}

#[test]
fn preallocated_kv_cache_grows_across_capacity_boundaries() {
    let device = Device::Cpu;
    let cfg = small_config();
    let model = build_detached_model(&cfg, &device);

    for prompt_len in [1usize, 7, 8, 9, 33] {
        let decode_steps = 32usize;
        let prompt = deterministic_prompt(1, prompt_len, cfg.vocab_size, &device);
        let mut cache = model.new_kv_cache();
        assert_eq!(cache.seq_len().unwrap(), 0);
        assert_eq!(cache.capacity(), 0);

        // Prefill into empty cache.
        let prefill_out = model
            .forward(&prompt, None, Some(&mut cache), false)
            .unwrap();
        assert_eq!(cache.seq_len().unwrap(), prompt_len);
        assert!(cache.capacity() >= prompt_len);
        assert!(cache.capacity().is_power_of_two());

        let mut all_tokens: Vec<u32> = prompt
            .to_vec2::<i64>()
            .unwrap()
            .into_iter()
            .flatten()
            .map(|t| t as u32)
            .collect();
        let mut step_logits: Vec<Tensor> = vec![prefill_out.logits];
        let mut next_tok = argmax_last_logits(step_logits.last().unwrap())[0];

        for step in 1..=decode_steps {
            all_tokens.push(next_tok);
            let step_in = Tensor::new(&[[next_tok]], &device).unwrap();
            let out = model
                .forward(&step_in, None, Some(&mut cache), false)
                .unwrap();

            let expected_len = prompt_len + step;
            assert_eq!(
                cache.seq_len().unwrap(),
                expected_len,
                "prompt_len={prompt_len}, step={step}"
            );
            assert!(
                cache.capacity() >= expected_len && cache.capacity().is_power_of_two(),
                "unexpected capacity {} for len {} (prompt_len={prompt_len})",
                cache.capacity(),
                expected_len
            );
            for (layer_idx, slot) in cache.layers().iter().enumerate() {
                let (k, v) = slot
                    .as_ref()
                    .unwrap_or_else(|| panic!("missing cache entry at layer {layer_idx}"));
                assert_eq!(
                    k.dims(),
                    &[1, expected_len, cfg.num_key_value_heads, cfg.head_dim]
                );
                assert_eq!(
                    v.dims(),
                    &[1, expected_len, cfg.num_key_value_heads, cfg.head_dim]
                );
            }

            next_tok = argmax_last_logits(&out.logits)[0];
            step_logits.push(out.logits);
        }

        // Compare concatenated incremental logits against a single full no-cache forward pass.
        let full_ids = Tensor::from_vec(
            all_tokens.iter().map(|&t| t as i64).collect::<Vec<_>>(),
            (1, all_tokens.len()),
            &device,
        )
        .unwrap();
        let full_out = model.forward(&full_ids, None, None, false).unwrap();
        let refs: Vec<&Tensor> = step_logits.iter().collect();
        let cached_logits = Tensor::cat(&refs, 1).unwrap();

        let diff = max_abs_diff(&cached_logits, &full_out.logits);
        assert!(
            diff < 1e-4,
            "prompt_len={prompt_len}: cached vs full logits max abs diff {diff} >= 1e-4"
        );

        cache.clear();
        assert_eq!(cache.seq_len().unwrap(), 0);
        assert_eq!(cache.capacity(), 0);
    }
}

#[test]
fn batched_decode_across_capacity_boundary_matches_no_cache() {
    let device = Device::Cpu;
    let cfg = small_config();
    let model = build_detached_model(&cfg, &device);
    let prompt = deterministic_prompt(2, 7, cfg.vocab_size, &device);

    let gen_cfg = GenerationConfig {
        max_new_tokens: 12,
        do_sample: false,
        eos_token_id: None,
        ..GenerationConfig::default()
    };
    let cached_seqs = generate(&model, &prompt, &gen_cfg).unwrap();
    let uncached_seqs = decode_no_cache_greedy(&model, &prompt, 12);
    assert_eq!(cached_seqs, uncached_seqs);
}
