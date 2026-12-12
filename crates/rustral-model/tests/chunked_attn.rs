//! Numerical forward and backward parity tests for query-chunked attention.

use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};
use rustral_model::{causal_lm_loss, RustralConfig, RustralModel};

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

fn check_chunked_vs_eager(
    n_heads: usize,
    n_kv_heads: usize,
    seq_len: usize,
    chunk_size: usize,
    with_mask: bool,
) {
    let device = Device::Cpu;
    let mut cfg = RustralConfig::new(32, 2, false);
    cfg.vocab_size = 64;
    cfg.num_attention_heads = n_heads;
    cfg.num_key_value_heads = n_kv_heads;
    cfg.head_dim = 32 / n_heads;
    cfg.intermediate_size = 64;
    cfg.max_position_embeddings = 64;

    let vm_eager = VarMap::new();
    let model_eager = RustralModel::new(
        &cfg,
        VarBuilder::from_varmap(&vm_eager, DType::F32, &device),
    )
    .unwrap();

    // Clone identical weights into a second VarMap for chunked attention.
    let vm_chunk = VarMap::new();
    let mut model_chunk = RustralModel::new(
        &cfg,
        VarBuilder::from_varmap(&vm_chunk, DType::F32, &device),
    )
    .unwrap();
    {
        let src = vm_eager.data().lock().unwrap();
        let dst = vm_chunk.data().lock().unwrap();
        for (name, var) in src.iter() {
            dst[name].set(var.as_tensor()).unwrap();
        }
    }
    model_chunk.set_attn_chunk_size(chunk_size);
    assert_eq!(model_chunk.attn_chunk_size(), chunk_size);

    let ids: Vec<i64> = (0..(2 * seq_len))
        .map(|i| ((i * 5 + 3) % 60 + 2) as i64)
        .collect();
    let input_ids = Tensor::from_vec(ids, (2, seq_len), &device).unwrap();
    let mask = if with_mask {
        let mut m = vec![1_u8; 2 * seq_len];
        m[0] = 0;
        m[seq_len + seq_len - 1] = 0;
        Some(Tensor::from_vec(m, (2, seq_len), &device).unwrap())
    } else {
        None
    };

    let out_eager = model_eager
        .forward(&input_ids, mask.as_ref(), None, true)
        .unwrap();
    let out_chunk = model_chunk
        .forward(&input_ids, mask.as_ref(), None, true)
        .unwrap();

    let logits_diff = max_abs_diff(&out_eager.logits, &out_chunk.logits);
    assert!(
        logits_diff < 5e-5,
        "logits mismatch (h={n_heads}, kv={n_kv_heads}, T={seq_len}, chunk={chunk_size}, mask={with_mask}): {logits_diff}"
    );

    let loss_eager = causal_lm_loss(&out_eager.logits, &input_ids).unwrap();
    let loss_chunk = causal_lm_loss(&out_chunk.logits, &input_ids).unwrap();
    let loss_diff =
        (loss_eager.to_scalar::<f32>().unwrap() - loss_chunk.to_scalar::<f32>().unwrap()).abs();
    assert!(
        loss_diff < 1e-5,
        "loss mismatch (h={n_heads}, kv={n_kv_heads}, T={seq_len}, chunk={chunk_size}, mask={with_mask}): {loss_diff}"
    );

    let grads_eager = loss_eager.backward().unwrap();
    let grads_chunk = loss_chunk.backward().unwrap();

    let src = vm_eager.data().lock().unwrap();
    let dst = vm_chunk.data().lock().unwrap();
    for (name, var_e) in src.iter() {
        let var_c = &dst[name];
        let ge = grads_eager
            .get(var_e.as_tensor())
            .unwrap_or_else(|| panic!("missing eager grad for {name}"));
        let gc = grads_chunk
            .get(var_c.as_tensor())
            .unwrap_or_else(|| panic!("missing chunked grad for {name}"));
        let gdiff = max_abs_diff(ge, gc);
        assert!(
            gdiff < 1e-4,
            "grad mismatch for '{name}' (h={n_heads}, kv={n_kv_heads}, T={seq_len}, chunk={chunk_size}, mask={with_mask}): {gdiff}"
        );
    }
}

#[test]
fn chunked_attention_matches_eager_forward_and_backward_gqa_and_mha() {
    // GQA (n_rep = 2), non-divisible chunk size, without and with padding mask.
    check_chunked_vs_eager(4, 2, 17, 5, false);
    check_chunked_vs_eager(4, 2, 17, 5, true);
    // Single-chunk path (chunk >= seq_len) still exercises CustomOp3 recomputation backward.
    check_chunked_vs_eager(4, 2, 12, 32, false);
    // MHA (n_rep = 1), small chunk size.
    check_chunked_vs_eager(4, 4, 15, 4, false);
    check_chunked_vs_eager(4, 4, 15, 4, true);
}
