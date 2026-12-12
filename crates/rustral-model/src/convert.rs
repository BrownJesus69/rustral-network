//! State-dict conversion and upstream MiniMind / HuggingFace checkpoint compatibility.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use serde::Deserialize;

use crate::config::RustralConfig;
use crate::error::{ModelError, Result};

const PTH_FALLBACK_KEYS: &[&str] = &["model", "state_dict", "model_state_dict"];

/// Options controlling checkpoint conversion.
#[derive(Debug, Clone, Default)]
pub struct ConvertOptions {
    /// Optional target floating-point dtype (`F16`, `BF16`, or `F32`). `None` preserves source dtypes.
    pub target_dtype: Option<DType>,
    /// Optional top-level dictionary key to extract from a `.pth` archive (e.g. `"model"`).
    pub pth_key: Option<String>,
}

/// Summary report returned by checkpoint conversion functions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvertReport {
    /// Number of tensors written to the output `.safetensors` file.
    pub tensor_count: usize,
    /// Total scalar elements across all written tensors.
    pub total_elements: usize,
    /// Output dtype label (`"f16"`, `"bf16"`, `"f32"`, or `"mixed"`).
    pub output_dtype: String,
    /// Number of tensor names that had `module.` / `_orig_mod.` prefixes stripped.
    pub stripped_prefixes: usize,
    /// Names of non-parameter RoPE buffers dropped during conversion.
    pub dropped_buffers: Vec<String>,
    /// Number of fused MoE expert layers unpacked into per-expert weights.
    pub unpacked_moe_layers: usize,
    /// Whether a redundant `lm_head.weight` was dropped because `tie_word_embeddings` is true.
    pub tied_lm_head_dropped: bool,
    /// Whether `model.embed_tokens.weight` or `lm_head.weight` was synthesized from its tied twin.
    pub tied_lm_head_synthesized: bool,
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

fn invalid(msg: impl Into<String>) -> ModelError {
    ModelError::InvalidInput(msg.into())
}

/// Loads raw `(name, tensor)` entries from a PyTorch `.pth` pickle archive onto CPU.
pub fn load_pth_state_dict(path: &Path, key: Option<&str>) -> Result<HashMap<String, Tensor>> {
    if !path.is_file() {
        return Err(invalid(format!("checkpoint not found: {}", path.display())));
    }
    let pairs = if let Some(k) = key {
        candle_core::pickle::read_all_with_key(path, Some(k))?
    } else {
        let mut p = candle_core::pickle::read_all(path)?;
        if p.is_empty() {
            for k in PTH_FALLBACK_KEYS {
                if let Ok(found) = candle_core::pickle::read_all_with_key(path, Some(k)) {
                    if !found.is_empty() {
                        p = found;
                        break;
                    }
                }
            }
        }
        p
    };
    if pairs.is_empty() {
        return Err(invalid(format!("no tensors found in {}", path.display())));
    }
    pairs
        .into_iter()
        .map(|(n, t)| Ok((n, t.to_device(&Device::Cpu)?)))
        .collect()
}

/// Loads tensors from a single `.safetensors` file onto CPU.
pub fn load_safetensors_state_dict(path: &Path) -> Result<HashMap<String, Tensor>> {
    if !path.is_file() {
        return Err(invalid(format!("file not found: {}", path.display())));
    }
    Ok(candle_core::safetensors::load(path, &Device::Cpu)?)
}

/// Loads tensors from a HuggingFace model directory (`model.safetensors`, sharded
/// `model.safetensors.index.json`, or `weights.safetensors`) or a direct `.safetensors` file.
pub fn load_hf_state_dict(path: &Path) -> Result<HashMap<String, Tensor>> {
    if path.is_file() {
        return load_safetensors_state_dict(path);
    }
    if !path.is_dir() {
        return Err(invalid(format!("HF path not found: {}", path.display())));
    }
    for single in ["model.safetensors", "weights.safetensors"] {
        let p = path.join(single);
        if p.is_file() {
            return load_safetensors_state_dict(&p);
        }
    }
    let idx_path = path.join("model.safetensors.index.json");
    if idx_path.is_file() {
        let index: SafetensorsIndex = serde_json::from_str(&fs::read_to_string(&idx_path)?)?;
        let shards: BTreeSet<&str> = index.weight_map.values().map(String::as_str).collect();
        if shards.is_empty() {
            return Err(invalid("empty weight_map in safetensors index"));
        }
        let mut combined = HashMap::with_capacity(index.weight_map.len());
        for shard in shards {
            combined.extend(load_safetensors_state_dict(&path.join(shard))?);
        }
        return Ok(combined);
    }
    Err(invalid("no safetensors found in HuggingFace directory"))
}

/// Normalizes raw state-dict names, buffers, MoE layouts, tied embeddings, and dtypes.
pub fn normalize_state_dict(
    raw: HashMap<String, Tensor>,
    config: Option<&RustralConfig>,
    target_dtype: Option<DType>,
) -> Result<(HashMap<String, Tensor>, ConvertReport)> {
    if let Some(cfg) = config {
        cfg.validate()?;
    }
    let mut stripped_prefixes = 0usize;
    let mut dropped_buffers = Vec::new();
    let mut cleaned = HashMap::with_capacity(raw.len());
    for (orig_name, tensor) in raw {
        let (name, stripped) = strip_wrapper_prefixes(&orig_name);
        stripped_prefixes += usize::from(stripped);
        if is_rope_buffer(&name) {
            dropped_buffers.push(name);
        } else {
            cleaned.insert(name, tensor);
        }
    }
    dropped_buffers.sort();

    let unpacked_moe_layers = unpack_fused_moe_experts(&mut cleaned)?;
    let (tied_lm_head_dropped, tied_lm_head_synthesized) =
        reconcile_tied_lm_head(&mut cleaned, config);

    let mut out = HashMap::with_capacity(cleaned.len());
    let mut total_elements = 0usize;
    let mut dtypes = BTreeSet::new();
    for (name, tensor) in cleaned {
        let cpu = tensor.to_device(&Device::Cpu)?;
        let converted = match target_dtype {
            Some(dt) if cpu.dtype().is_float() => cpu.to_dtype(dt)?,
            _ => cpu,
        }
        .contiguous()?;
        total_elements += converted.elem_count();
        dtypes.insert(format!("{:?}", converted.dtype()).to_ascii_lowercase());
        out.insert(name, converted);
    }
    if let Some(cfg) = config {
        validate_against_config(&out, cfg)?;
    }

    let output_dtype = match dtypes.len() {
        0 => "empty".to_owned(),
        1 => dtypes.into_iter().next().unwrap_or_default(),
        _ => "mixed".to_owned(),
    };
    let tensor_count = out.len();
    Ok((
        out,
        ConvertReport {
            tensor_count,
            total_elements,
            output_dtype,
            stripped_prefixes,
            dropped_buffers,
            unpacked_moe_layers,
            tied_lm_head_dropped,
            tied_lm_head_synthesized,
        },
    ))
}

fn write_normalized(
    raw: HashMap<String, Tensor>,
    cfg: Option<&RustralConfig>,
    out: &Path,
    opts: &ConvertOptions,
) -> Result<ConvertReport> {
    let (tensors, report) = normalize_state_dict(raw, cfg, opts.target_dtype)?;
    save_safetensors_atomic(&tensors, out)?;
    Ok(report)
}

/// Converts a PyTorch `.pth` checkpoint into a Rustral `.safetensors` file.
pub fn convert_pth_to_safetensors(
    pth: &Path,
    cfg: Option<&RustralConfig>,
    out: &Path,
    opts: &ConvertOptions,
) -> Result<ConvertReport> {
    write_normalized(
        load_pth_state_dict(pth, opts.pth_key.as_deref())?,
        cfg,
        out,
        opts,
    )
}

/// Converts a HuggingFace model directory (or `.safetensors` file) into a Rustral `.safetensors` file.
pub fn convert_hf_to_safetensors(
    hf: &Path,
    cfg: Option<&RustralConfig>,
    out: &Path,
    opts: &ConvertOptions,
) -> Result<ConvertReport> {
    write_normalized(load_hf_state_dict(hf)?, cfg, out, opts)
}

/// Normalizes and/or casts a `.safetensors` file into a new `.safetensors` file.
pub fn convert_safetensors(
    input: &Path,
    cfg: Option<&RustralConfig>,
    out: &Path,
    opts: &ConvertOptions,
) -> Result<ConvertReport> {
    write_normalized(load_safetensors_state_dict(input)?, cfg, out, opts)
}

/// Writes `tensors` to `path` atomically via a sibling `.tmp` file.
pub fn save_safetensors_atomic(tensors: &HashMap<String, Tensor>, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    candle_core::safetensors::save(tensors, &tmp)?;
    if let Err(err) = fs::rename(&tmp, path) {
        if path.exists() {
            fs::remove_file(path)?;
            fs::rename(&tmp, path)?;
        } else {
            return Err(ModelError::Io(err));
        }
    }
    Ok(())
}

fn strip_wrapper_prefixes(name: &str) -> (String, bool) {
    let (mut cur, mut stripped) = (name, false);
    loop {
        if let Some(r) = cur.strip_prefix("module.") {
            cur = r;
            stripped = true;
        } else if let Some(r) = cur.strip_prefix("_orig_mod.") {
            cur = r;
            stripped = true;
        } else {
            return (cur.to_owned(), stripped);
        }
    }
}

fn is_rope_buffer(name: &str) -> bool {
    let leaf = name.rsplit('.').next().unwrap_or(name);
    leaf.starts_with("freqs_") || name.ends_with(".rotary_emb.inv_freq")
}

fn reconcile_tied_lm_head(
    tensors: &mut HashMap<String, Tensor>,
    cfg: Option<&RustralConfig>,
) -> (bool, bool) {
    let tie = cfg.map_or(true, |c| c.tie_word_embeddings);
    let has_emb = tensors.contains_key("model.embed_tokens.weight");
    let has_head = tensors.contains_key("lm_head.weight");
    if tie && !has_emb && has_head {
        if let Some(h) = tensors.remove("lm_head.weight") {
            tensors.insert("model.embed_tokens.weight".to_owned(), h);
            return (false, true);
        }
    } else if tie && has_emb && has_head {
        tensors.remove("lm_head.weight");
        return (true, false);
    } else if !tie && has_emb && !has_head {
        if let Some(e) = tensors.get("model.embed_tokens.weight").cloned() {
            tensors.insert("lm_head.weight".to_owned(), e);
            return (false, true);
        }
    }
    (false, false)
}

fn bad_shape(expected: String, actual: &[usize]) -> ModelError {
    ModelError::InvalidShape {
        expected,
        actual: format!("{actual:?}"),
    }
}

fn unpack_fused_moe_experts(tensors: &mut HashMap<String, Tensor>) -> Result<usize> {
    let prefixes: Vec<String> = tensors
        .keys()
        .filter_map(|k| k.strip_suffix(".gate_up_proj").map(ToOwned::to_owned))
        .collect();
    let mut unpacked = 0usize;
    for p in prefixes {
        let Some(gu) = tensors.remove(&format!("{p}.gate_up_proj")) else {
            continue;
        };
        let (n_exp, two_m, _) = gu.dims3()?;
        if two_m % 2 != 0 {
            return Err(bad_shape(
                "even dim1 for gate_up_proj".to_owned(),
                gu.dims(),
            ));
        }
        let m = two_m / 2;
        for e in 0..n_exp {
            let s = gu.narrow(0, e, 1)?.squeeze(0)?;
            let gate = s.narrow(0, 0, m)?.contiguous()?;
            let up = s.narrow(0, m, m)?.contiguous()?;
            tensors.insert(format!("{p}.{e}.gate_proj.weight"), gate);
            tensors.insert(format!("{p}.{e}.up_proj.weight"), up);
        }
        if let Some(down) = tensors.remove(&format!("{p}.down_proj")) {
            let (d_exp, _, _) = down.dims3()?;
            if d_exp != n_exp {
                return Err(bad_shape(format!("[{n_exp}, hidden, inter]"), down.dims()));
            }
            for e in 0..n_exp {
                let d = down.narrow(0, e, 1)?.squeeze(0)?.contiguous()?;
                tensors.insert(format!("{p}.{e}.down_proj.weight"), d);
            }
        }
        unpacked += 1;
    }
    Ok(unpacked)
}

fn check_tensor(tensors: &HashMap<String, Tensor>, name: &str, shape: &[usize]) -> Result<()> {
    let t = tensors
        .get(name)
        .ok_or_else(|| invalid(format!("missing weight '{name}'")))?;
    if t.dims() != shape {
        return Err(bad_shape(format!("{name} {shape:?}"), t.dims()));
    }
    Ok(())
}

fn check_ffn(tensors: &HashMap<String, Tensor>, prefix: &str, h: usize, m: usize) -> Result<()> {
    check_tensor(tensors, &format!("{prefix}.gate_proj.weight"), &[m, h])?;
    check_tensor(tensors, &format!("{prefix}.up_proj.weight"), &[m, h])?;
    check_tensor(tensors, &format!("{prefix}.down_proj.weight"), &[h, m])
}

fn validate_against_config(tensors: &HashMap<String, Tensor>, cfg: &RustralConfig) -> Result<()> {
    let (h, hd) = (cfg.hidden_size, cfg.head_dim);
    let (q_dim, kv_dim) = (cfg.num_attention_heads * hd, cfg.num_key_value_heads * hd);
    check_tensor(tensors, "model.embed_tokens.weight", &[cfg.vocab_size, h])?;
    check_tensor(tensors, "model.norm.weight", &[h])?;
    if !cfg.tie_word_embeddings {
        check_tensor(tensors, "lm_head.weight", &[cfg.vocab_size, h])?;
    }
    for i in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{i}");
        for (suf, sh) in [
            ("self_attn.q_proj.weight", [q_dim, h].as_slice()),
            ("self_attn.k_proj.weight", [kv_dim, h].as_slice()),
            ("self_attn.v_proj.weight", [kv_dim, h].as_slice()),
            ("self_attn.o_proj.weight", [h, q_dim].as_slice()),
            ("self_attn.q_norm.weight", [hd].as_slice()),
            ("self_attn.k_norm.weight", [hd].as_slice()),
            ("input_layernorm.weight", [h].as_slice()),
            ("post_attention_layernorm.weight", [h].as_slice()),
        ] {
            check_tensor(tensors, &format!("{p}.{suf}"), sh)?;
        }
        if cfg.use_moe {
            let gate = format!("{p}.mlp.gate.weight");
            check_tensor(tensors, &gate, &[cfg.num_experts, h])?;
            for e in 0..cfg.num_experts {
                check_ffn(
                    tensors,
                    &format!("{p}.mlp.experts.{e}"),
                    h,
                    cfg.moe_intermediate_size,
                )?;
            }
        } else {
            check_ffn(tensors, &format!("{p}.mlp"), h, cfg.intermediate_size)?;
        }
    }
    Ok(())
}
