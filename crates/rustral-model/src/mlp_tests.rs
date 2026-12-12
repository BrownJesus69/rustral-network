use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{ops::softmax, VarBuilder, VarMap};

use super::*;

/// Naive per-expert loop reference implementation for MoE parity unit testing.
fn naive_moe_reference(
    moe: &MoeFeedForward,
    x: &Tensor,
    num_experts_per_tok: usize,
    norm_topk_prob: bool,
) -> Tensor {
    let (bsz, seq_len, hidden_dim) = x.dims3().unwrap();
    let n_tokens = bsz * seq_len;
    let x_flat = x.reshape((n_tokens, hidden_dim)).unwrap();
    let scores = softmax(&moe.gate().forward(&x_flat).unwrap(), D::Minus1).unwrap();
    let scores_vec = scores.to_vec2::<f32>().unwrap();

    let mut out_rows = vec![vec![0.0_f32; hidden_dim]; n_tokens];
    for (tok, row) in scores_vec.iter().enumerate() {
        let mut ranked: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let topk = &ranked[..num_experts_per_tok];
        let weight_sum: f32 = topk.iter().map(|(_, w)| *w).sum();

        let tok_x = x_flat.narrow(0, tok, 1).unwrap();
        for &(expert_idx, raw_w) in topk {
            let w = if norm_topk_prob {
                if num_experts_per_tok > 1 {
                    raw_w / (weight_sum + 1e-20)
                } else {
                    1.0
                }
            } else {
                raw_w
            };
            let expert_out = moe.experts()[expert_idx]
                .forward(&tok_x)
                .unwrap()
                .squeeze(0)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            for (dst, &src) in out_rows[tok].iter_mut().zip(expert_out.iter()) {
                *dst += src * w;
            }
        }
    }

    let flat: Vec<f32> = out_rows.into_iter().flatten().collect();
    Tensor::from_vec(flat, (bsz, seq_len, hidden_dim), x.device()).unwrap()
}

#[test]
fn sorted_dispatch_matches_naive_reference() {
    let device = Device::Cpu;
    for k in [1usize, 2usize] {
        let mut cfg = RustralConfig::new(32, 1, true);
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 8;
        cfg.intermediate_size = 64;
        cfg.moe_intermediate_size = 64;
        cfg.num_experts = 4;
        cfg.num_experts_per_tok = k;
        cfg.norm_topk_prob = true;

        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let moe = MoeFeedForward::load(&cfg, vb).unwrap();

        let x = Tensor::randn(0.0_f32, 1.0_f32, (2, 7, 32), &device).unwrap();
        let (actual, _aux) = moe.forward(&x, true).unwrap();
        let expected = naive_moe_reference(&moe, &x, k, cfg.norm_topk_prob);

        let max_diff: f32 = (&actual - &expected)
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
            max_diff < 1e-5,
            "MoE sorted dispatch vs naive reference max diff {max_diff} >= 1e-5 (k={k})"
        );
    }
}
