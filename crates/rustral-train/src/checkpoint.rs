//! Checkpoint export and exact-resume persistence (addresses upstream #992).
//!
//! Inference weights live exclusively in `<out_dir>/<name>.safetensors` (in `--save-dtype`,
//! defaulting to `f16` with `f32` fallback), while resumable training state lives in
//! `<checkpoints_dir>/<name>_resume/` (`state.json`, `optimizer.safetensors`,
//! `weights.safetensors` in full precision `f32`). No duplicate of the `out/` inference file is
//! written inside the resume directory.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use candle_nn::VarMap;
use rustral_model::{LoraConfig, RustralConfig, RustralModel};
use serde::{Deserialize, Serialize};

use crate::config::TrainConfig;
use crate::device::{resolve_save_dtype, TrainDType};
use crate::error::{Result, TrainError};
use crate::optim::AdamW;
use crate::preset::TrainMode;

/// Serialized training cursor and configuration written to `<resume_dir>/state.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResumeState {
    /// Training mode (`pretrain`, `sft`, `lora`).
    pub mode: TrainMode,
    /// Completed optimizer steps across the run.
    pub step: usize,
    /// Current 0-based epoch index.
    pub epoch: u64,
    /// Exact sample cursor within the current epoch's [`EpochSampler`](rustral_data::EpochSampler).
    pub sampler_position: usize,
    /// RNG seed used for model initialization and epoch shuffling.
    pub seed: u64,
    /// Completed optimizer step counter inside [`AdamW`].
    pub optimizer_step: u64,
    /// Total optimizer steps skipped by the NaN/inf guard.
    pub skipped_steps: usize,
    /// Consecutive skipped steps at checkpoint time.
    pub consecutive_skipped_steps: usize,
    /// Model architecture configuration.
    pub model_config: RustralConfig,
    /// LoRA adapter configuration when `mode == TrainMode::Lora`.
    pub lora_config: Option<LoraConfig>,
}

/// Paths produced by [`save_checkpoint`].
#[derive(Debug, Clone)]
pub struct SavedCheckpoint {
    /// Path to the inference-only safetensors export (`out/<name>.safetensors`).
    pub weights_path: PathBuf,
    /// Path to the full-precision resume directory (`checkpoints/<name>_resume/`).
    pub resume_dir: PathBuf,
}

/// Resolves the inference weights directory (`<out_root>/out`) and checkpoints directory
/// (`checkpoints_override` or `<out_root>/checkpoints`).
pub fn resolve_output_dirs(
    out_root: &Path,
    checkpoints_override: Option<&Path>,
) -> (PathBuf, PathBuf) {
    let weights_dir = out_root.join("out");
    let checkpoints_dir = checkpoints_override
        .map(Path::to_path_buf)
        .unwrap_or_else(|| out_root.join("checkpoints"));
    (weights_dir, checkpoints_dir)
}

/// Returns the default resume directory path `<checkpoints_dir>/<run_name>_resume`.
pub fn default_resume_dir(checkpoints_dir: &Path, run_name: &str) -> PathBuf {
    checkpoints_dir.join(format!("{run_name}_resume"))
}

/// Saves both the inference weights (`out/<run_name>.safetensors`) and the resumable checkpoint
/// (`checkpoints/<run_name>_resume/{state.json,optimizer.safetensors,weights.safetensors}`).
#[allow(clippy::too_many_arguments)]
pub fn save_checkpoint(
    out_root: &Path,
    checkpoints_override: Option<&Path>,
    run_name: &str,
    model: &RustralModel,
    trainable_varmap: &VarMap,
    optimizer: &AdamW,
    state: &ResumeState,
    save_dtype: TrainDType,
) -> Result<SavedCheckpoint> {
    let (weights_dir, checkpoints_dir) = resolve_output_dirs(out_root, checkpoints_override);
    fs::create_dir_all(&weights_dir)?;
    let resume_dir = default_resume_dir(&checkpoints_dir, run_name);
    fs::create_dir_all(&resume_dir)?;

    let export_dtype = resolve_save_dtype(save_dtype);
    let weights_path = weights_dir.join(format!("{run_name}.safetensors"));

    // 1. Export inference-only weights to out/<run_name>.safetensors.
    let export_tensors = if state.mode == TrainMode::Lora {
        model.lora_tensors(Some(export_dtype))?
    } else {
        varmap_to_cpu_tensors(trainable_varmap, export_dtype)?
    };
    save_safetensors_atomic(&export_tensors, &weights_path)?;

    // 2. Save full-precision trainable weights inside checkpoints/<run_name>_resume/weights.safetensors.
    let resume_weights_path = resume_dir.join("weights.safetensors");
    let resume_weights = if state.mode == TrainMode::Lora {
        model.lora_tensors(Some(DType::F32))?
    } else {
        varmap_to_cpu_tensors(trainable_varmap, DType::F32)?
    };
    save_safetensors_atomic(&resume_weights, &resume_weights_path)?;

    // 3. Save optimizer moments to checkpoints/<run_name>_resume/optimizer.safetensors.
    let (_opt_step, opt_tensors) = optimizer.export_state()?;
    let opt_path = resume_dir.join("optimizer.safetensors");
    save_safetensors_atomic(&opt_tensors, &opt_path)?;

    // 4. Save training metadata to checkpoints/<run_name>_resume/state.json.
    let state_path = resume_dir.join("state.json");
    let state_json = serde_json::to_string_pretty(state)?;
    write_bytes_atomic(&state_path, state_json.as_bytes())?;

    Ok(SavedCheckpoint {
        weights_path,
        resume_dir,
    })
}

/// Reads `state.json` from a resume checkpoint directory.
pub fn load_resume_state(resume_dir: &Path) -> Result<ResumeState> {
    let state_path = resume_dir.join("state.json");
    if !state_path.exists() {
        return Err(TrainError::Checkpoint(format!(
            "resume state file not found: {}",
            state_path.display()
        )));
    }
    let raw = fs::read_to_string(&state_path)?;
    Ok(serde_json::from_str(&raw)?)
}

/// Restores full-precision trainable weights and optimizer state from `resume_dir`.
pub fn restore_checkpoint(
    resume_dir: &Path,
    trainable_varmap: &VarMap,
    optimizer: &mut AdamW,
    target_dtype: DType,
    device: &Device,
) -> Result<ResumeState> {
    let state = load_resume_state(resume_dir)?;

    let weights_path = resume_dir.join("weights.safetensors");
    if !weights_path.exists() {
        return Err(TrainError::Checkpoint(format!(
            "resume weights file not found: {}",
            weights_path.display()
        )));
    }
    load_weights_into_varmap(&weights_path, trainable_varmap, target_dtype, device)?;

    let opt_path = resume_dir.join("optimizer.safetensors");
    if !opt_path.exists() {
        return Err(TrainError::Checkpoint(format!(
            "resume optimizer file not found: {}",
            opt_path.display()
        )));
    }
    let opt_tensors = candle_core::safetensors::load(&opt_path, &Device::Cpu)?;
    optimizer.import_state(state.optimizer_step, &opt_tensors)?;

    Ok(state)
}

/// Loads tensors from a safetensors file into matching `Var` entries in `varmap`.
///
/// Returns the number of tensors restored. Errors if any parameter in `varmap` is missing from the
/// file or has an incompatible shape.
pub fn load_weights_into_varmap(
    path: &Path,
    varmap: &VarMap,
    target_dtype: DType,
    device: &Device,
) -> Result<usize> {
    let loaded = candle_core::safetensors::load(path, device)?;
    let data = varmap
        .data()
        .lock()
        .map_err(|_| TrainError::LockPoisoned("VarMap"))?;

    let mut restored = 0usize;
    for (name, var) in data.iter() {
        let src = loaded.get(name).ok_or_else(|| {
            TrainError::Checkpoint(format!("weight '{name}' not found in {}", path.display()))
        })?;
        if src.dims() != var.dims() {
            return Err(TrainError::Checkpoint(format!(
                "weight '{name}' shape mismatch in {}: expected {:?}, got {:?}",
                path.display(),
                var.dims(),
                src.dims()
            )));
        }
        let cast = src.to_dtype(target_dtype)?;
        var.set(&cast)?;
        restored += 1;
    }
    Ok(restored)
}

/// Copies all tensors from `varmap` onto CPU cast to `dtype`.
pub fn varmap_to_cpu_tensors(varmap: &VarMap, dtype: DType) -> Result<HashMap<String, Tensor>> {
    let data = varmap
        .data()
        .lock()
        .map_err(|_| TrainError::LockPoisoned("VarMap"))?;
    let mut out = HashMap::with_capacity(data.len());
    for (name, var) in data.iter() {
        let cpu = var.as_tensor().to_device(&Device::Cpu)?.to_dtype(dtype)?;
        out.insert(name.clone(), cpu);
    }
    Ok(out)
}

fn save_safetensors_atomic(tensors: &HashMap<String, Tensor>, path: &Path) -> Result<()> {
    let tmp = tmp_path(path);
    candle_core::safetensors::save(tensors, &tmp)?;
    replace_file(&tmp, path)?;
    Ok(())
}

fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = tmp_path(path);
    fs::write(&tmp, bytes)?;
    replace_file(&tmp, path)?;
    Ok(())
}

fn tmp_path(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

fn replace_file(tmp: &Path, dst: &Path) -> Result<()> {
    if let Err(err) = fs::rename(tmp, dst) {
        if dst.exists() {
            fs::remove_file(dst)?;
            fs::rename(tmp, dst)?;
        } else {
            return Err(TrainError::Io(err));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn save_step_checkpoint(
    config: &TrainConfig,
    model: &RustralModel,
    trainable_varmap: &VarMap,
    optimizer: &AdamW,
    step: usize,
    epoch: u64,
    sampler_position: usize,
    skipped_steps: usize,
    consecutive_skipped_steps: usize,
    model_cfg: &RustralConfig,
    lora_cfg: &Option<LoraConfig>,
) -> Result<SavedCheckpoint> {
    let ckpt_state = ResumeState {
        mode: config.mode,
        step,
        epoch,
        sampler_position,
        seed: config.seed,
        optimizer_step: optimizer.step_count(),
        skipped_steps,
        consecutive_skipped_steps,
        model_config: model_cfg.clone(),
        lora_config: lora_cfg.clone(),
    };
    save_checkpoint(
        &config.out_dir,
        config.checkpoints_dir.as_deref(),
        &config.run_name,
        model,
        trainable_varmap,
        optimizer,
        &ckpt_state,
        config.save_dtype,
    )
}
