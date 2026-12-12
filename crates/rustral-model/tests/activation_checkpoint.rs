//! CPU checkpoint equivalence for all parameters, including tied embeddings and MoE routing.
use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};
use rustral_model::{causal_lm_loss, RustralConfig, RustralModel};
fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
    (a - b)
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
#[test]
fn checkpoint_cpu_parameter_gradients_match() {
    for (moe, tied, lora) in [
        (false, false, false),
        (false, true, false),
        (true, false, false),
        (false, false, true),
    ] {
        let dev = Device::Cpu;
        let mut cfg = RustralConfig::new(32, 3, moe);
        cfg.vocab_size = 64;
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 8;
        cfg.intermediate_size = 64;
        cfg.max_position_embeddings = 32;
        cfg.tie_word_embeddings = tied;
        cfg.num_experts = 2;
        cfg.num_experts_per_tok = 1;
        let vm = VarMap::new();
        let mut model =
            RustralModel::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &dev)).unwrap();
        if lora {
            model
                .apply_lora(
                    &rustral_model::LoraConfig::new(4, Some(8.0)),
                    VarBuilder::from_varmap(&vm, DType::F32, &dev).pp("lora"),
                )
                .unwrap();
        }
        model.set_attn_chunk_size(3);
        let ids = Tensor::from_vec((0u32..14).collect(), (2, 7), &dev).unwrap();
        let mask = Tensor::new(&[[1u8, 1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 1]], &dev).unwrap();
        let labels = Tensor::new(
            &[[0i64, 1, 2, -100, 4, 5, 6], [7, -100, 9, 10, 11, 12, 13]],
            &dev,
        )
        .unwrap();
        let regular = model.forward(&ids, Some(&mask), None, true).unwrap();
        let (checked, tape) = model.forward_checkpointed(&ids, Some(&mask)).unwrap();
        assert!(max_diff(&regular.logits, &checked.logits) < 1e-5);
        let loss = ((causal_lm_loss(&regular.logits, &labels).unwrap() + regular.aux_loss)
            .unwrap()
            * 0.25)
            .unwrap();
        let checked_loss = ((causal_lm_loss(&checked.logits, &labels).unwrap() + checked.aux_loss)
            .unwrap()
            * 0.25)
            .unwrap();
        let a = loss.backward().unwrap();
        let b = tape.backward(&checked_loss).unwrap();
        let weights = vm.data().lock().unwrap();
        for (name, var) in weights.iter() {
            match (a.get(var), b.get(var)) {
                (Some(a), Some(b)) => assert!(
                    max_diff(a, b) < 1e-5,
                    "gradient mismatch for {name} (moe={moe},tied={tied}): {}",
                    max_diff(a, b)
                ),
                (None, None) => {}
                _ => panic!("gradient presence mismatch for {name}"),
            }
        }
        let parameter_ids: std::collections::HashSet<_> =
            weights.values().map(|v| v.id()).collect();
        assert!(
            b.get_ids().all(|id| parameter_ids.contains(id)),
            "checkpoint retained constant/activation gradients"
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
fn checkpoint_cuda_mixed_precision_gradients_match() {
    let dev = Device::new_cuda(0).unwrap();
    for dtype in [DType::F32, DType::BF16] {
        let mut cfg = RustralConfig::new(64, 2, false);
        cfg.vocab_size = 97;
        cfg.num_attention_heads = 2;
        cfg.num_key_value_heads = 1;
        cfg.head_dim = 32;
        cfg.intermediate_size = 128;
        cfg.max_position_embeddings = 32;
        let vm = VarMap::new();
        let master =
            RustralModel::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &dev)).unwrap();
        let mut model = master.cast_for_step(dtype).unwrap();
        model.set_attn_chunk_size(3);
        let ids = Tensor::from_vec((0u32..14).collect(), (2, 7), &dev).unwrap();
        let labels = ids.to_dtype(DType::I64).unwrap();
        let normal = model.forward(&ids, None, None, true).unwrap();
        let (checked, tape) = model.forward_checkpointed(&ids, None).unwrap();
        let a = causal_lm_loss(&normal.logits, &labels)
            .unwrap()
            .backward()
            .unwrap();
        let loss = causal_lm_loss(&checked.logits, &labels).unwrap();
        let b = tape.backward(&loss).unwrap();
        let weights = vm.data().lock().unwrap();
        for (name, w) in weights.iter() {
            let a = a.get(w).unwrap();
            let b = b.get(w).unwrap();
            let diff = max_diff(a, b);
            let scale = a
                .abs()
                .unwrap()
                .flatten_all()
                .unwrap()
                .max(0)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
                .max(1e-6);
            let tol = if dtype == DType::F32 { 1e-5 } else { 2e-2 };
            assert!(
                diff <= tol * scale,
                "{name}: checkpoint gradient error {diff}, scale {scale}"
            );
        }
    }
}
