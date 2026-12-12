//! Golden PyTorch parity integration tests for `rustral-model`.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use rustral_model::{
    causal_lm_loss, generate, precompute_freqs_cis, GenerationConfig, RustralConfig, RustralModel,
};
use safetensors::{Dtype as SafeDtype, SafeTensors};

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures")
}

fn load_safetensors_cpu(path: &Path) -> HashMap<String, Tensor> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let st = SafeTensors::deserialize(&bytes)
        .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
    let mut out = HashMap::new();
    for (name, view) in st.tensors() {
        let dtype = match view.dtype() {
            SafeDtype::F32 => DType::F32,
            SafeDtype::F64 => DType::F64,
            SafeDtype::F16 => DType::F16,
            SafeDtype::BF16 => DType::BF16,
            SafeDtype::I64 => DType::I64,
            SafeDtype::U32 => DType::U32,
            SafeDtype::U8 => DType::U8,
            other => panic!("unsupported safetensors dtype {other:?} for tensor {name}"),
        };
        let tensor = Tensor::from_raw_buffer(view.data(), dtype, view.shape(), &Device::Cpu)
            .unwrap_or_else(|e| panic!("failed to load tensor {name}: {e}"));
        out.insert(name, tensor);
    }
    out
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    let a = a.to_dtype(DType::F32).unwrap();
    let b = b.to_dtype(DType::F32).unwrap();
    assert_eq!(
        a.dims(),
        b.dims(),
        "shape mismatch: {:?} vs {:?}",
        a.dims(),
        b.dims()
    );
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

fn run_fixture_parity(case_name: &str) -> (Tensor, Tensor) {
    let case_dir = fixtures_dir().join(case_name);
    let config_str = fs::read_to_string(case_dir.join("config.json")).unwrap();
    let config: RustralConfig = serde_json::from_str(&config_str).unwrap();

    let weight_bytes = fs::read(case_dir.join("weights.safetensors")).unwrap();
    let vb = VarBuilder::from_buffered_safetensors(weight_bytes, DType::F32, &Device::Cpu).unwrap();
    let model = RustralModel::new(&config, vb).unwrap();

    let io = load_safetensors_cpu(&case_dir.join("io.safetensors"));
    let input_ids = &io["input_ids"];
    let labels = &io["labels"];
    let expected_logits = &io["logits"];
    let expected_loss = io["loss"].flatten_all().unwrap().to_vec1::<f32>().unwrap()[0];
    let expected_aux = io["aux_loss"]
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()[0];
    let expected_inc_logits = &io["incremental_logits"];
    let expected_greedy = io["greedy_ids"].to_vec2::<i64>().unwrap();
    let expected_rope_cos = &io["rope_cos"];
    let expected_rope_sin = &io["rope_sin"];

    // 1. Full forward pass (train=true so aux_loss is computed).
    let out = model.forward(input_ids, None, None, true).unwrap();
    let logits_diff = max_abs_diff(&out.logits, expected_logits);
    assert!(
        logits_diff < 1e-4,
        "[{case_name}] logits max abs diff {logits_diff} >= 1e-4"
    );

    // 2. Causal LM loss and MoE aux_loss.
    let loss_val = causal_lm_loss(&out.logits, labels)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    let loss_diff = (loss_val - expected_loss).abs();
    assert!(
        loss_diff < 1e-5,
        "[{case_name}] loss diff {loss_diff} >= 1e-5 (got {loss_val}, expected {expected_loss})"
    );

    let aux_val = out.aux_loss.to_scalar::<f32>().unwrap();
    if !config.use_moe {
        assert_eq!(aux_val, 0.0, "[{case_name}] dense aux_loss must be 0.0");
    }
    let aux_diff = (aux_val - expected_aux).abs();
    assert!(
        aux_diff < 1e-6,
        "[{case_name}] aux_loss diff {aux_diff} >= 1e-6 (got {aux_val}, expected {expected_aux})"
    );

    // 3. Incremental KV-cache logits: [:, :8] followed by [:, 8:].
    let seq_len = input_ids.dim(1).unwrap();
    let prefix = input_ids.narrow(1, 0, 8).unwrap();
    let suffix = input_ids.narrow(1, 8, seq_len - 8).unwrap();
    let mut cache = model.new_kv_cache();
    let out1 = model
        .forward(&prefix, None, Some(&mut cache), true)
        .unwrap();
    let out2 = model
        .forward(&suffix, None, Some(&mut cache), true)
        .unwrap();
    let inc_logits = Tensor::cat(&[&out1.logits, &out2.logits], 1).unwrap();
    let inc_diff = max_abs_diff(&inc_logits, expected_inc_logits);
    assert!(
        inc_diff < 1e-4,
        "[{case_name}] incremental_logits max abs diff {inc_diff} >= 1e-4"
    );

    // 4. Greedy generation from prompt input_ids[:, :5] for 10 new tokens, no EOS.
    let prompt = input_ids.narrow(1, 0, 5).unwrap();
    let gen_cfg = GenerationConfig {
        max_new_tokens: 10,
        do_sample: false,
        eos_token_id: None,
        ..GenerationConfig::default()
    };
    let generated = generate(&model, &prompt, &gen_cfg).unwrap();
    let expected_greedy_u32: Vec<Vec<u32>> = expected_greedy
        .into_iter()
        .map(|row| row.into_iter().map(|v| v as u32).collect())
        .collect();
    assert_eq!(
        generated, expected_greedy_u32,
        "[{case_name}] greedy_ids mismatch"
    );

    // 5. RoPE cos/sin first 32 rows.
    let (cos, sin) = precompute_freqs_cis(
        config.head_dim,
        config.max_position_embeddings,
        config.rope_theta,
        config.rope_scaling.as_ref(),
        &Device::Cpu,
    )
    .unwrap();
    let cos32 = cos.narrow(0, 0, 32).unwrap();
    let sin32 = sin.narrow(0, 0, 32).unwrap();
    let cos_diff = max_abs_diff(&cos32, expected_rope_cos);
    let sin_diff = max_abs_diff(&sin32, expected_rope_sin);
    assert!(
        cos_diff < 1e-6,
        "[{case_name}] rope_cos max abs diff {cos_diff} >= 1e-6"
    );
    assert!(
        sin_diff < 1e-6,
        "[{case_name}] rope_sin max abs diff {sin_diff} >= 1e-6"
    );

    (cos32, sin32)
}

#[test]
fn parity_dense() {
    run_fixture_parity("dense");
}

#[test]
fn parity_moe_k1() {
    run_fixture_parity("moe_k1");
}

#[test]
fn parity_moe_k2() {
    run_fixture_parity("moe_k2");
}

#[test]
fn parity_dense_yarn_and_differs_from_dense() {
    let (dense_cos, dense_sin) = run_fixture_parity("dense");
    let (yarn_cos, yarn_sin) = run_fixture_parity("dense_yarn");

    let cos_delta = max_abs_diff(&dense_cos, &yarn_cos);
    let sin_delta = max_abs_diff(&dense_sin, &yarn_sin);
    assert!(
        cos_delta > 1e-3 && sin_delta > 1e-3,
        "YaRN RoPE tables must differ from dense (cos_delta={cos_delta}, sin_delta={sin_delta})"
    );
}
