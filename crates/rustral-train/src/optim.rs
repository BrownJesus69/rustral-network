//! Resumable decoupled `AdamW` optimizer, reference cosine LR schedule, and gradient accumulator.

use std::collections::HashMap;
use std::f64::consts::PI;

use candle_core::backprop::GradStore;
use candle_core::{DType, Device, Tensor, Var};
use candle_nn::VarMap;
use serde::{Deserialize, Serialize};

use crate::error::{Result, TrainError};

/// Reference cosine learning rate schedule with optional linear warmup.
///
/// Matches `trainer_utils.py::get_lr`:
/// - `warmup = max(1, floor(warmup_ratio * total_steps))` if `warmup_ratio > 0`, else `0`
/// - for `current_step <= warmup` (when `warmup > 0`): `lr * current_step / warmup`
/// - otherwise: `lr * (0.1 + 0.45 * (1 + cos(pi * (current_step - warmup) / max(1, total_steps - warmup))))`
pub fn get_lr(current_step: usize, total_steps: usize, lr: f64, warmup_ratio: f64) -> f64 {
    let warmup = if warmup_ratio > 0.0 {
        ((warmup_ratio * (total_steps as f64)).floor() as usize).max(1)
    } else {
        0
    };
    if warmup > 0 && current_step <= warmup {
        return lr * (current_step as f64) / (warmup as f64);
    }
    let denom = total_steps.saturating_sub(warmup).max(1) as f64;
    let progress = current_step.saturating_sub(warmup) as f64;
    let angle = PI * progress / denom;
    lr * (0.1 + 0.45 * (1.0 + angle.cos()))
}

/// Hyperparameters for [`AdamW`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AdamWConfig {
    /// Learning rate.
    pub lr: f64,
    /// Exponential decay rate for the first moment estimate (`m`, default `0.9`).
    pub beta1: f64,
    /// Exponential decay rate for the second moment estimate (`v`, default `0.999`).
    pub beta2: f64,
    /// Denominator epsilon for numerical stability (default `1e-8`).
    pub eps: f64,
    /// Decoupled weight decay coefficient (default `0.01`).
    pub weight_decay: f64,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 5e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
        }
    }
}

impl AdamWConfig {
    /// Validates optimizer hyperparameters.
    pub fn validate(&self) -> Result<()> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(TrainError::InvalidConfig(
                "lr must be finite and >= 0".into(),
            ));
        }
        if !(0.0..1.0).contains(&self.beta1) || !(0.0..1.0).contains(&self.beta2) {
            return Err(TrainError::InvalidConfig(
                "beta1 and beta2 must be in [0, 1)".into(),
            ));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(TrainError::InvalidConfig(
                "eps must be finite and > 0".into(),
            ));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(TrainError::InvalidConfig(
                "weight_decay must be finite and >= 0".into(),
            ));
        }
        Ok(())
    }
}

/// Decoupled AdamW optimizer with full state export/import (`m`, `v`, `step`) for exact resume.
#[derive(Debug)]
pub struct AdamW {
    params: Vec<(String, Var)>,
    m: Vec<Tensor>,
    v: Vec<Tensor>,
    step: u64,
    config: AdamWConfig,
}

impl AdamW {
    /// Creates an [`AdamW`] optimizer over sorted named `(name, Var)` pairs.
    pub fn new(mut named_params: Vec<(String, Var)>, config: AdamWConfig) -> Result<Self> {
        config.validate()?;
        named_params.sort_by(|a, b| a.0.cmp(&b.0));

        let mut m = Vec::with_capacity(named_params.len());
        let mut v = Vec::with_capacity(named_params.len());
        for (_, var) in &named_params {
            let shape = var.shape();
            let device = var.device();
            m.push(Tensor::zeros(shape, DType::F32, device)?);
            v.push(Tensor::zeros(shape, DType::F32, device)?);
        }

        Ok(Self {
            params: named_params,
            m,
            v,
            step: 0,
            config,
        })
    }

    /// Creates an [`AdamW`] optimizer over all variables registered in `varmap`.
    pub fn from_varmap(varmap: &VarMap, config: AdamWConfig) -> Result<Self> {
        let data = varmap
            .data()
            .lock()
            .map_err(|_| TrainError::LockPoisoned("VarMap"))?;
        let named_params: Vec<(String, Var)> =
            data.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        drop(data);
        Self::new(named_params, config)
    }

    /// Returns the sorted `(name, Var)` parameter slice owned by this optimizer.
    pub fn params(&self) -> &[(String, Var)] {
        &self.params
    }

    /// Returns the current completed optimizer step count.
    pub fn step_count(&self) -> u64 {
        self.step
    }

    /// Returns the current learning rate.
    pub fn lr(&self) -> f64 {
        self.config.lr
    }

    /// Updates the learning rate for subsequent steps.
    pub fn set_lr(&mut self, lr: f64) {
        self.config.lr = lr;
    }

    /// Applies one decoupled AdamW step using pre-accumulated (and clipped) gradients keyed by
    /// parameter name.
    pub fn step_grads(&mut self, grads: &HashMap<String, Tensor>) -> Result<()> {
        self.step += 1;
        let step_f = self.step as f64;
        let lr = self.config.lr;
        let beta1 = self.config.beta1;
        let beta2 = self.config.beta2;
        let eps = self.config.eps;
        let wd = self.config.weight_decay;

        let bias_corr1 = 1.0 - beta1.powf(step_f);
        let bias_corr2 = 1.0 - beta2.powf(step_f);
        let step_size = lr / bias_corr1;
        let decay_factor = 1.0 - lr * wd;

        for (idx, (name, var)) in self.params.iter().enumerate() {
            let Some(grad_raw) = grads.get(name) else {
                continue;
            };
            let grad = grad_raw.to_dtype(DType::F32)?;
            let next_m = ((&self.m[idx] * beta1)? + (&grad * (1.0 - beta1))?)?;
            let next_v = ((&self.v[idx] * beta2)? + (grad.sqr()? * (1.0 - beta2))?)?;

            let v_hat = (&next_v / bias_corr2)?;
            let denom = (v_hat.sqrt()? + eps)?;
            let update = (&next_m / denom)?;

            let param_f32 = var.as_tensor().to_dtype(DType::F32)?;
            let decayed = (&param_f32 * decay_factor)?;
            let updated = (decayed - (update * step_size)?)?;
            let final_param = if var.dtype() == DType::F32 {
                updated
            } else {
                updated.to_dtype(var.dtype())?
            };
            var.set(&final_param)?;
            self.m[idx] = next_m;
            self.v[idx] = next_v;
        }
        Ok(())
    }

    /// Convenience single-batch step directly from a `GradStore`.
    pub fn step(&mut self, grads: &GradStore) -> Result<()> {
        let mut map = HashMap::with_capacity(self.params.len());
        for (name, var) in &self.params {
            if let Some(g) = grads.get(var.as_tensor()) {
                map.insert(name.clone(), g.to_dtype(DType::F32)?);
            }
        }
        self.step_grads(&map)
    }

    /// Exports optimizer state (`step`, CPU `m.<name>` and `v.<name>` tensors) for checkpointing.
    pub fn export_state(&self) -> Result<(u64, HashMap<String, Tensor>)> {
        let mut tensors = HashMap::with_capacity(self.params.len() * 2 + 1);
        tensors.insert(
            "optimizer.step".to_string(),
            Tensor::new(self.step as i64, &Device::Cpu)?,
        );
        for (idx, (name, _)) in self.params.iter().enumerate() {
            tensors.insert(format!("m.{name}"), self.m[idx].to_device(&Device::Cpu)?);
            tensors.insert(format!("v.{name}"), self.v[idx].to_device(&Device::Cpu)?);
        }
        Ok((self.step, tensors))
    }

    /// Restores optimizer state from exported `(step, tensors)`.
    pub fn import_state(&mut self, step: u64, tensors: &HashMap<String, Tensor>) -> Result<()> {
        for (idx, (name, var)) in self.params.iter().enumerate() {
            let m_key = format!("m.{name}");
            let v_key = format!("v.{name}");
            let m_src = tensors.get(&m_key).ok_or_else(|| {
                TrainError::Checkpoint(format!("missing optimizer tensor '{m_key}'"))
            })?;
            let v_src = tensors.get(&v_key).ok_or_else(|| {
                TrainError::Checkpoint(format!("missing optimizer tensor '{v_key}'"))
            })?;
            if m_src.dims() != var.dims() || v_src.dims() != var.dims() {
                return Err(TrainError::Checkpoint(format!(
                    "optimizer moment shape mismatch for '{name}': expected {:?}, got m={:?} v={:?}",
                    var.dims(),
                    m_src.dims(),
                    v_src.dims()
                )));
            }
            self.m[idx] = m_src.to_device(var.device())?.to_dtype(DType::F32)?;
            self.v[idx] = v_src.to_device(var.device())?.to_dtype(DType::F32)?;
        }
        self.step = step;
        Ok(())
    }
}

/// Accumulates `F32` gradients across micro-batches and computes/clips global L2 norm.
#[derive(Debug, Default)]
pub struct GradAccumulator {
    grads: HashMap<String, Tensor>,
}

impl GradAccumulator {
    /// Creates an empty gradient accumulator.
    pub fn new() -> Self {
        Self {
            grads: HashMap::new(),
        }
    }

    /// Adds gradients from `store` for each tracked `(name, Var)` in `params`.
    pub fn accumulate(&mut self, params: &[(String, Var)], store: &GradStore) -> Result<()> {
        for (name, var) in params {
            if let Some(g) = store.get(var.as_tensor()) {
                let g_f32 = g.to_dtype(DType::F32)?;
                if let Some(existing) = self.grads.get_mut(name) {
                    *existing = existing.add(&g_f32)?;
                } else {
                    self.grads.insert(name.clone(), g_f32);
                }
            }
        }
        Ok(())
    }

    /// Computes the global L2 norm across all accumulated gradients in `f64`.
    ///
    /// Because every element is squared before summation, any `NaN` or `+/-Inf` gradient produces a
    /// non-finite norm without risk of `+Inf + -Inf` cancellation.
    pub fn global_norm(&self) -> Result<f64> {
        let mut sq_sum = 0.0_f64;
        for g in self.grads.values() {
            let part = g.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
            sq_sum += part;
        }
        Ok(sq_sum.sqrt())
    }

    /// Clips all accumulated gradients in place so their global L2 norm is at most `max_norm`.
    ///
    /// Returns the pre-clipping global L2 norm. If the norm is non-finite, leaves gradients
    /// untouched and returns the non-finite value so the caller's NaN/inf guard can skip the step.
    pub fn clip_global_norm(&mut self, max_norm: f64) -> Result<f64> {
        let total_norm = self.global_norm()?;
        if !total_norm.is_finite() {
            return Ok(total_norm);
        }
        if max_norm > 0.0 && total_norm > max_norm {
            let scale = max_norm / (total_norm + 1e-6);
            for g in self.grads.values_mut() {
                *g = (&*g * scale)?;
            }
        }
        Ok(total_norm)
    }

    /// Clears all accumulated gradients.
    pub fn clear(&mut self) {
        self.grads.clear();
    }

    /// Takes the accumulated gradient map, leaving the accumulator empty.
    pub fn take(&mut self) -> HashMap<String, Tensor> {
        std::mem::take(&mut self.grads)
    }
}
