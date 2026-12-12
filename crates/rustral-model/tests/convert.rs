//! Tests for `rustral_model::convert` (PyTorch `.pth`, HuggingFace dirs, `--to-f16`, round-trip).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use rustral_model::{
    convert_hf_to_safetensors, convert_pth_to_safetensors, convert_safetensors,
    load_safetensors_state_dict, normalize_state_dict, ConvertOptions, RustralConfig, RustralModel,
};

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures")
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

fn load_model_logits(weights_path: &Path, cfg: &RustralConfig, input_ids: &Tensor) -> Tensor {
    let bytes = fs::read(weights_path).unwrap();
    let vb = VarBuilder::from_buffered_safetensors(bytes, DType::F32, &Device::Cpu).unwrap();
    let model = RustralModel::new(cfg, vb).unwrap();
    model.forward(input_ids, None, None, false).unwrap().logits
}

#[test]
fn convert_fixture_safetensors_roundtrip_gives_identical_logits() {
    let case_dir = fixtures_dir().join("dense");
    let cfg: RustralConfig =
        serde_json::from_str(&fs::read_to_string(case_dir.join("config.json")).unwrap()).unwrap();
    let io = candle_core::safetensors::load(case_dir.join("io.safetensors"), &Device::Cpu).unwrap();
    let input_ids = &io["input_ids"];

    let orig_weights = case_dir.join("weights.safetensors");
    let orig_logits = load_model_logits(&orig_weights, &cfg, input_ids);

    let out_dir =
        std::env::temp_dir().join(format!("rustral_convert_roundtrip_{}", std::process::id()));
    fs::create_dir_all(&out_dir).unwrap();
    let converted_f32 = out_dir.join("dense_roundtrip.safetensors");
    let converted_f16 = out_dir.join("dense_f16.safetensors");

    let report = convert_safetensors(
        &orig_weights,
        Some(&cfg),
        &converted_f32,
        &ConvertOptions::default(),
    )
    .unwrap();
    assert!(report.tied_lm_head_dropped);
    assert_eq!(report.output_dtype, "f32");

    let rt_logits = load_model_logits(&converted_f32, &cfg, input_ids);
    assert_eq!(
        max_abs_diff(&orig_logits, &rt_logits),
        0.0,
        "f32 round-trip must produce bit-identical logits"
    );

    // Also verify `--to-f16` conversion produces F16 tensors and matches closely.
    let f16_report = convert_safetensors(
        &orig_weights,
        Some(&cfg),
        &converted_f16,
        &ConvertOptions {
            target_dtype: Some(DType::F16),
            pth_key: None,
        },
    )
    .unwrap();
    assert_eq!(f16_report.output_dtype, "f16");
    let f16_loaded = load_safetensors_state_dict(&converted_f16).unwrap();
    assert!(f16_loaded.values().all(|t| t.dtype() == DType::F16));
    let f16_logits = load_model_logits(&converted_f16, &cfg, input_ids);
    assert!(max_abs_diff(&orig_logits, &f16_logits) < 1e-2);

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn convert_pth_strips_module_prefix_drops_freqs_and_matches_fixture_logits() {
    let case_dir = fixtures_dir().join("dense");
    let cfg: RustralConfig =
        serde_json::from_str(&fs::read_to_string(case_dir.join("config.json")).unwrap()).unwrap();
    let io = candle_core::safetensors::load(case_dir.join("io.safetensors"), &Device::Cpu).unwrap();
    let input_ids = &io["input_ids"];
    let orig_logits = load_model_logits(&case_dir.join("weights.safetensors"), &cfg, input_ids);

    // Build a real PyTorch .pth archive with DDP `module.` prefixes and `freqs_*` buffers.
    let mut raw = load_safetensors_state_dict(&case_dir.join("weights.safetensors")).unwrap();
    let mut pth_tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    for (name, tensor) in raw.drain() {
        let dims = tensor.dims().to_vec();
        let data = tensor
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        pth_tensors.push((format!("module.{name}"), dims, data));
    }
    pth_tensors.push((
        "module.model.freqs_cos".to_owned(),
        vec![4, 4],
        vec![1.0; 16],
    ));
    pth_tensors.push((
        "module.model.freqs_sin".to_owned(),
        vec![4, 4],
        vec![0.0; 16],
    ));

    let out_dir = std::env::temp_dir().join(format!("rustral_convert_pth_{}", std::process::id()));
    fs::create_dir_all(&out_dir).unwrap();
    let pth_path = out_dir.join("minimind_ddp.pth");
    write_minimal_pth(&pth_path, &pth_tensors);

    let converted = out_dir.join("from_pth.safetensors");
    let report = convert_pth_to_safetensors(
        &pth_path,
        Some(&cfg),
        &converted,
        &ConvertOptions::default(),
    )
    .unwrap();
    assert!(report.stripped_prefixes >= 10);
    assert_eq!(
        report.dropped_buffers,
        vec!["model.freqs_cos".to_owned(), "model.freqs_sin".to_owned()]
    );
    assert!(report.tied_lm_head_dropped);

    let pth_logits = load_model_logits(&converted, &cfg, input_ids);
    assert_eq!(max_abs_diff(&orig_logits, &pth_logits), 0.0);

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn convert_hf_sharded_and_fused_moe_unpacking() {
    let case_dir = fixtures_dir().join("moe_k1");
    let cfg: RustralConfig =
        serde_json::from_str(&fs::read_to_string(case_dir.join("config.json")).unwrap()).unwrap();
    let io = candle_core::safetensors::load(case_dir.join("io.safetensors"), &Device::Cpu).unwrap();
    let input_ids = &io["input_ids"];
    let orig_logits = load_model_logits(&case_dir.join("weights.safetensors"), &cfg, input_ids);

    // Pack MoE experts into transformers-5.0 fused gate_up_proj + down_proj layout and split into 2 shards.
    let mut sd = load_safetensors_state_dict(&case_dir.join("weights.safetensors")).unwrap();
    for l in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{l}.mlp.experts");
        let mut gates = Vec::new();
        let mut ups = Vec::new();
        let mut downs = Vec::new();
        for e in 0..cfg.num_experts {
            gates.push(sd.remove(&format!("{p}.{e}.gate_proj.weight")).unwrap());
            ups.push(sd.remove(&format!("{p}.{e}.up_proj.weight")).unwrap());
            downs.push(sd.remove(&format!("{p}.{e}.down_proj.weight")).unwrap());
        }
        let g = Tensor::stack(&gates, 0).unwrap();
        let u = Tensor::stack(&ups, 0).unwrap();
        let gu = Tensor::cat(&[&g, &u], 1).unwrap().contiguous().unwrap();
        let d = Tensor::stack(&downs, 0).unwrap().contiguous().unwrap();
        sd.insert(format!("{p}.gate_up_proj"), gu);
        sd.insert(format!("{p}.down_proj"), d);
    }

    let out_dir =
        std::env::temp_dir().join(format!("rustral_convert_hf_moe_{}", std::process::id()));
    let hf_dir = out_dir.join("hf_model");
    fs::create_dir_all(&hf_dir).unwrap();

    let mut shard1 = HashMap::new();
    let mut shard2 = HashMap::new();
    let mut weight_map = serde_json::Map::new();
    for (idx, (k, v)) in sd.into_iter().enumerate() {
        if idx % 2 == 0 {
            weight_map.insert(
                k.clone(),
                serde_json::json!("model-00001-of-00002.safetensors"),
            );
            shard1.insert(k, v);
        } else {
            weight_map.insert(
                k.clone(),
                serde_json::json!("model-00002-of-00002.safetensors"),
            );
            shard2.insert(k, v);
        }
    }
    candle_core::safetensors::save(&shard1, hf_dir.join("model-00001-of-00002.safetensors"))
        .unwrap();
    candle_core::safetensors::save(&shard2, hf_dir.join("model-00002-of-00002.safetensors"))
        .unwrap();
    let index_json = serde_json::json!({ "weight_map": weight_map });
    fs::write(
        hf_dir.join("model.safetensors.index.json"),
        serde_json::to_string_pretty(&index_json).unwrap(),
    )
    .unwrap();

    let converted = out_dir.join("moe_from_hf.safetensors");
    let report =
        convert_hf_to_safetensors(&hf_dir, Some(&cfg), &converted, &ConvertOptions::default())
            .unwrap();
    assert_eq!(report.unpacked_moe_layers, cfg.num_hidden_layers);

    let hf_logits = load_model_logits(&converted, &cfg, input_ids);
    assert_eq!(max_abs_diff(&orig_logits, &hf_logits), 0.0);

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn normalize_rejects_mismatched_config_without_panicking() {
    let case_dir = fixtures_dir().join("dense");
    let raw = load_safetensors_state_dict(&case_dir.join("weights.safetensors")).unwrap();
    let wrong_cfg = RustralConfig::new(128, 4, false);
    let err = normalize_state_dict(raw, Some(&wrong_cfg), None).unwrap_err();
    assert!(!err.to_string().is_empty());
}

// --- Minimal pure-Rust PyTorch .pth (ZIP + Pickle v2) writer for tests ---

fn write_minimal_pth(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) {
    let mut pkl = Vec::new();
    pkl.extend_from_slice(&[0x80, 0x02]); // PROTO 2
    pkl.push(b'}'); // EMPTY_DICT
    pkl.push(b'('); // MARK

    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    for (idx, (name, dims, data)) in tensors.iter().enumerate() {
        let storage_key = idx.to_string();
        push_binunicode(&mut pkl, name);
        push_global(&mut pkl, "torch._utils", "_rebuild_tensor_v2");
        pkl.push(b'('); // outer args MARK

        // storage persistent id tuple
        pkl.push(b'(');
        push_binunicode(&mut pkl, "storage");
        push_global(&mut pkl, "torch", "FloatStorage");
        push_binunicode(&mut pkl, &storage_key);
        push_binunicode(&mut pkl, "cpu");
        push_binint(&mut pkl, data.len() as i32);
        pkl.push(b't');
        pkl.push(b'Q'); // BINPERSID

        push_binint(&mut pkl, 0); // storage_offset

        // size tuple
        pkl.push(b'(');
        for &d in dims {
            push_binint(&mut pkl, d as i32);
        }
        pkl.push(b't');

        // contiguous strides tuple
        let mut strides = vec![1usize; dims.len()];
        for i in (0..dims.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * dims[i + 1];
        }
        pkl.push(b'(');
        for s in strides {
            push_binint(&mut pkl, s as i32);
        }
        pkl.push(b't');

        pkl.push(0x89); // NEWFALSE (requires_grad)
        push_global(&mut pkl, "collections", "OrderedDict");
        pkl.push(b')'); // EMPTY_TUPLE
        pkl.push(b'R'); // REDUCE

        pkl.push(b't'); // outer args TUPLE
        pkl.push(b'R'); // REDUCE _rebuild_tensor_v2

        let mut raw_bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }
        files.push((format!("archive/data/{storage_key}"), raw_bytes));
    }

    pkl.push(b'u'); // SETITEMS
    pkl.push(b'.'); // STOP
    files.insert(0, ("archive/data.pkl".to_owned(), pkl));

    let zip_bytes = build_stored_zip(&files);
    fs::write(path, zip_bytes).unwrap();
}

fn push_binunicode(buf: &mut Vec<u8>, s: &str) {
    buf.push(b'X');
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_global(buf: &mut Vec<u8>, module: &str, name: &str) {
    buf.push(b'c');
    buf.extend_from_slice(module.as_bytes());
    buf.push(b'\n');
    buf.extend_from_slice(name.as_bytes());
    buf.push(b'\n');
}

fn push_binint(buf: &mut Vec<u8>, v: i32) {
    buf.push(b'J');
    buf.extend_from_slice(&v.to_le_bytes());
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn build_stored_zip(entries: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    for (name, data) in entries {
        let offset = out.len() as u32;
        let crc = crc32(data);
        let len = data.len() as u32;
        let nb = name.as_bytes();
        let nlen = nb.len() as u16;

        // Local file header (method = 0 STORE).
        out.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&[0u8; 8]);
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(nb);
        out.extend_from_slice(data);

        // Central directory header.
        central.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&[0u8; 8]);
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&len.to_le_bytes());
        central.extend_from_slice(&len.to_le_bytes());
        central.extend_from_slice(&nlen.to_le_bytes());
        central.extend_from_slice(&[0u8; 12]);
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(nb);
    }

    let cd_offset = out.len() as u32;
    let cd_size = central.len() as u32;
    let count = entries.len() as u16;
    out.extend_from_slice(&central);
    out.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    out.extend_from_slice(&[0u8; 4]);
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}
