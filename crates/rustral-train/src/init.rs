//! Deterministic seeded parameter initialization and model/checkpoint bootstrap helpers.

use std::collections::HashMap;
use std::f64::consts::TAU;
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rustral_model::{apply_lora, LoraConfig, RustralConfig, RustralModel};
use tracing::{info, warn};

use crate::checkpoint::{
    default_resume_dir, load_resume_state, load_weights_into_varmap, resolve_output_dirs,
    restore_checkpoint,
};
use crate::config::{ResumeSource, StepObjective, TrainConfig, TrainRuntimeOptions};
use crate::device::{log_device_memory, resolve_device, validate_device_dtype, ResolvedDevice};
use crate::error::{Result, TrainError};
use crate::optim::{AdamW, AdamWConfig};
use crate::preset::TrainMode;
use crate::summary::{compute_param_counts, RunSummary};

/// Deterministically initializes all tensors in `varmap` using `seed`:
/// - `*norm.weight`: `1.0`
/// - `*.lora.B.weight`: `0.0`
/// - all other weights (embeddings, linear projections, `*.lora.A.weight`): `N(0, 0.02)`
///
/// Works identically across CPU, CUDA, and Metal (avoiding Candle's unseedable CPU RNG).
pub fn reseed_varmap(varmap: &VarMap, seed: u64) -> Result<()> {
    let data = varmap
        .data()
        .lock()
        .map_err(|_| TrainError::LockPoisoned("VarMap"))?;
    let mut keys: Vec<String> = data.keys().cloned().collect();
    keys.sort();

    let mut rng = StdRng::seed_from_u64(seed);
    for key in keys {
        let Some(var) = data.get(&key) else {
            continue;
        };
        let n = var.elem_count();
        let vals: Vec<f32> = if key.ends_with("norm.weight") {
            vec![1.0_f32; n]
        } else if key.ends_with(".lora.B.weight") {
            vec![0.0_f32; n]
        } else {
            sample_normal(&mut rng, n, 0.0, 0.02)
        };
        let tensor = Tensor::from_vec(vals, var.shape(), &Device::Cpu)?
            .to_device(var.device())?
            .to_dtype(var.dtype())?;
        var.set(&tensor)?;
    }
    Ok(())
}

fn sample_normal(rng: &mut StdRng, n: usize, mean: f64, std: f64) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        let u1 = rng.random::<f64>().max(1e-12);
        let u2 = rng.random::<f64>();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        out.push((mean + std * r * theta.cos()) as f32);
        if i + 1 < n {
            out.push((mean + std * r * theta.sin()) as f32);
        }
        i += 2;
    }
    out
}

pub(crate) fn resolve_resume_dir(
    spec: Option<&ResumeSource>,
    checkpoints_dir: &Path,
    run_name: &str,
) -> Result<Option<PathBuf>> {
    match spec {
        None => Ok(None),
        Some(ResumeSource::Path(dir)) => {
            if !dir.join("state.json").exists() {
                return Err(TrainError::Checkpoint(format!(
                    "explicit resume directory missing state.json: {}",
                    dir.display()
                )));
            }
            Ok(Some(dir.clone()))
        }
        Some(ResumeSource::Auto) => {
            let candidate = default_resume_dir(checkpoints_dir, run_name);
            if candidate.join("state.json").exists() {
                Ok(Some(candidate))
            } else {
                warn!(
                    "no existing resume checkpoint found at {}; starting fresh",
                    candidate.display()
                );
                Ok(None)
            }
        }
    }
}

pub(crate) fn build_model_and_varmap(
    config: &TrainConfig,
    model_cfg: &RustralConfig,
    lora_cfg: Option<&LoraConfig>,
    is_resuming: bool,
    dtype: DType,
    device: &Device,
) -> Result<(RustralModel, VarMap)> {
    match config.mode {
        TrainMode::Pretrain
        | TrainMode::Sft
        | TrainMode::Dpo
        | TrainMode::Distill
        | TrainMode::Grpo => {
            let varmap = VarMap::new();
            let vb = VarBuilder::from_varmap(&varmap, dtype, device);
            let model = RustralModel::new(model_cfg, vb)?;
            reseed_varmap(&varmap, config.seed)?;
            if !is_resuming {
                if let Some(ref weight_path) = config.from_weight {
                    load_weights_into_varmap(weight_path, &varmap, dtype, device)?;
                }
            }
            Ok((model, varmap))
        }
        TrainMode::Lora => {
            let lora_cfg = lora_cfg.ok_or_else(|| {
                TrainError::InvalidConfig("lora_config is required for TrainMode::Lora".into())
            })?;
            let frozen_tensors: HashMap<String, Tensor> = if let Some(ref path) = config.from_weight
            {
                let loaded = candle_core::safetensors::load(path, device)?;
                let mut cast = HashMap::with_capacity(loaded.len());
                for (k, v) in loaded {
                    cast.insert(k, v.to_dtype(dtype)?);
                }
                cast
            } else {
                let init_map = VarMap::new();
                let init_vb = VarBuilder::from_varmap(&init_map, dtype, device);
                let _init_model = RustralModel::new(model_cfg, init_vb)?;
                reseed_varmap(&init_map, config.seed)?;
                let data = init_map
                    .data()
                    .lock()
                    .map_err(|_| TrainError::LockPoisoned("init VarMap"))?;
                data.iter()
                    .map(|(k, v)| (k.clone(), v.as_tensor().detach()))
                    .collect()
            };
            let base_vb = VarBuilder::from_tensors(frozen_tensors, dtype, device);
            let mut model = RustralModel::new(model_cfg, base_vb)?;
            let lora_varmap = VarMap::new();
            let adapted = apply_lora(&mut model, lora_cfg, &lora_varmap, dtype)?;
            reseed_varmap(&lora_varmap, config.seed.wrapping_add(1))?;
            info!(
                "applied LoRA (rank={}, scaling={:.3}) to {} square linear modules",
                lora_cfg.rank,
                lora_cfg.scaling(),
                adapted
            );
            Ok((model, lora_varmap))
        }
    }
}

pub(crate) fn count_varmap_elems(varmap: &VarMap) -> Result<usize> {
    let data = varmap
        .data()
        .lock()
        .map_err(|_| TrainError::LockPoisoned("VarMap"))?;
    Ok(data.values().map(|v| v.elem_count()).sum())
}

/// Builds a frozen (non-differentiable, no-`Var`) [`RustralModel`] on `device` in `dtype`.
///
/// Weights are loaded from `weight_path` when provided; otherwise detached clones are copied from
/// `clone_from` when provided (useful when initializing a DPO/GRPO reference model identical to a
/// freshly seeded policy); otherwise deterministic seeded weights are generated using `seed`.
pub fn build_frozen_model(
    model_cfg: &RustralConfig,
    weight_path: Option<&Path>,
    clone_from: Option<&VarMap>,
    seed: u64,
    dtype: DType,
    device: &Device,
) -> Result<RustralModel> {
    let frozen_tensors: HashMap<String, Tensor> = if let Some(path) = weight_path {
        let loaded = candle_core::safetensors::load(path, device)?;
        let mut cast = HashMap::with_capacity(loaded.len());
        for (k, v) in loaded {
            cast.insert(k, v.to_dtype(dtype)?.detach());
        }
        cast
    } else if let Some(varmap) = clone_from {
        let data = varmap
            .data()
            .lock()
            .map_err(|_| TrainError::LockPoisoned("VarMap"))?;
        let mut cloned = HashMap::with_capacity(data.len());
        for (k, v) in data.iter() {
            cloned.insert(
                k.clone(),
                v.as_tensor().to_device(device)?.to_dtype(dtype)?.detach(),
            );
        }
        cloned
    } else {
        let init_map = VarMap::new();
        let init_vb = VarBuilder::from_varmap(&init_map, dtype, device);
        let _init_model = RustralModel::new(model_cfg, init_vb)?;
        reseed_varmap(&init_map, seed)?;
        let data = init_map
            .data()
            .lock()
            .map_err(|_| TrainError::LockPoisoned("init VarMap"))?;
        data.iter()
            .map(|(k, v)| (k.clone(), v.as_tensor().detach()))
            .collect()
    };

    let vb = VarBuilder::from_tensors(frozen_tensors, dtype, device);
    Ok(RustralModel::new(model_cfg, vb)?)
}

pub(crate) struct BootstrapState {
    pub(crate) resolved: ResolvedDevice,
    pub(crate) compute_dtype: DType,
    pub(crate) use_mixed_precision: bool,
    pub(crate) model_cfg: RustralConfig,
    pub(crate) lora_cfg: Option<LoraConfig>,
    pub(crate) model: RustralModel,
    pub(crate) trainable_varmap: VarMap,
    pub(crate) optimizer: AdamW,
    pub(crate) global_step: usize,
    pub(crate) start_epoch: u64,
    pub(crate) start_sampler_pos: usize,
    pub(crate) skipped_steps: usize,
    pub(crate) consec_skips: usize,
    pub(crate) total_steps: usize,
}

pub(crate) fn bootstrap_training(
    config: &TrainConfig,
    micro_batches_per_epoch: usize,
    objective: &mut dyn StepObjective,
    options: &TrainRuntimeOptions,
) -> Result<BootstrapState> {
    config.validate()?;
    let resolved = resolve_device(config.device, config.dtype)?;
    let param_dtype = options.param_dtype.to_candle();
    let compute_dtype = resolved.dtype;
    let use_mixed_precision = param_dtype != compute_dtype;
    if use_mixed_precision {
        validate_device_dtype(
            &resolved.device,
            &resolved.device_label,
            options.param_dtype,
        )?;
        info!(
            "mixed_precision: compute_dtype={} param_dtype={}",
            resolved.train_dtype, options.param_dtype
        );
    }
    if !resolved.device.is_cpu() {
        resolved.device.set_seed(config.seed)?;
    }

    let (_, ckpt_dir) = resolve_output_dirs(&config.out_dir, config.checkpoints_dir.as_deref());
    let resume_dir = resolve_resume_dir(config.resume.as_ref(), &ckpt_dir, &config.run_name)?;
    let resume_meta = match &resume_dir {
        Some(dir) => Some(load_resume_state(dir)?),
        None => None,
    };

    let model_cfg = resume_meta
        .as_ref()
        .map(|s| s.model_config.clone())
        .unwrap_or_else(|| config.model_config.clone());
    let lora_cfg = resume_meta
        .as_ref()
        .and_then(|s| s.lora_config.clone())
        .or_else(|| config.lora_config.clone());

    let (mut model, trainable_varmap) = build_model_and_varmap(
        config,
        &model_cfg,
        lora_cfg.as_ref(),
        resume_dir.is_some(),
        param_dtype,
        &resolved.device,
    )?;
    model.set_attn_chunk_size(options.attn_chunk_size);

    let mut optimizer = AdamW::from_varmap(
        &trainable_varmap,
        AdamWConfig {
            lr: config.lr,
            weight_decay: config.weight_decay,
            ..AdamWConfig::default()
        },
    )?;

    let (global_step, start_epoch, start_sampler_pos, skipped_steps, consec_skips) =
        if let Some(ref dir) = resume_dir {
            let state = restore_checkpoint(
                dir,
                &trainable_varmap,
                &mut optimizer,
                param_dtype,
                &resolved.device,
            )?;
            info!(
                "resumed from {} (epoch={}, step={}, sampler_pos={}, skipped={})",
                dir.display(),
                state.epoch,
                state.step,
                state.sampler_position,
                state.skipped_steps
            );
            (
                state.step,
                state.epoch,
                state.sampler_position,
                state.skipped_steps,
                state.consecutive_skipped_steps,
            )
        } else {
            (0usize, 0u64, 0usize, 0usize, 0usize)
        };

    objective.on_init(&model, &trainable_varmap, resolved.dtype, &resolved.device)?;

    let opt_per_epoch = micro_batches_per_epoch.div_ceil(config.accum_steps).max(1);
    let total_steps = config
        .max_steps
        .unwrap_or_else(|| opt_per_epoch.saturating_mul(config.epochs as usize))
        .max(1);

    let summary = RunSummary {
        mode: config.mode,
        preset: config.preset,
        params: compute_param_counts(&model_cfg, count_varmap_elems(&trainable_varmap)?),
        use_moe: model_cfg.use_moe,
        tokens_per_opt_step: config.batch_size * config.accum_steps * config.max_seq_len,
        total_steps,
        epochs: config.epochs,
        max_seq_len: config.max_seq_len,
        dtype: resolved.train_dtype,
        device: resolved.device_label.clone(),
    };
    summary.log();
    log_device_memory("startup", &resolved.device);

    Ok(BootstrapState {
        resolved,
        compute_dtype,
        use_mixed_precision,
        model_cfg,
        lora_cfg,
        model,
        trainable_varmap,
        optimizer,
        global_step,
        start_epoch,
        start_sampler_pos,
        skipped_steps,
        consec_skips,
        total_steps,
    })
}
