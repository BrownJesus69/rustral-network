//! Low-Rank Adaptation (LoRA) layers, safetensors serialization, and weight merging.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use candle_core::{DType, Device, Module, Tensor, Var};
use candle_nn::{init, linear_no_bias, Linear, VarBuilder, VarMap};
use serde::{Deserialize, Serialize};

use crate::error::{ModelError, Result};
use crate::model::RustralModel;

/// Configuration for Low-Rank Adaptation (LoRA) layers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraConfig {
    /// Bottleneck rank `r` (default `16`).
    pub rank: usize,
    /// Scaling numerator `alpha`; defaults to `rank` when `None` (`scaling = alpha / rank`).
    pub alpha: Option<f64>,
}

impl Default for LoraConfig {
    fn default() -> Self {
        Self {
            rank: 16,
            alpha: None,
        }
    }
}

impl LoraConfig {
    /// Creates a LoRA configuration with the given `rank` and optional `alpha`.
    pub fn new(rank: usize, alpha: Option<f64>) -> Self {
        Self { rank, alpha }
    }

    /// Effective output scaling factor `alpha / rank` (`1.0` when `alpha` is `None`).
    pub fn scaling(&self) -> f64 {
        self.alpha.unwrap_or(self.rank as f64) / (self.rank as f64)
    }

    /// Validates LoRA hyperparameters.
    pub fn validate(&self) -> Result<()> {
        if self.rank == 0 {
            return Err(ModelError::InvalidConfig("LoRA rank must be > 0".into()));
        }
        if !self.scaling().is_finite() {
            return Err(ModelError::InvalidConfig(
                "LoRA scaling must be finite".into(),
            ));
        }
        Ok(())
    }
}

/// Low-rank residual adapter computing `scaling * B(A(x))`.
#[derive(Debug, Clone)]
pub struct LoraAdapter {
    pub(crate) a: Linear,
    pub(crate) b: Linear,
    pub(crate) scaling: f64,
}

impl LoraAdapter {
    /// Initializes a new LoRA adapter with `A ~ N(0, 0.02)` and `B = 0`.
    pub fn new(in_f: usize, out_f: usize, cfg: &LoraConfig, vb: VarBuilder) -> Result<Self> {
        cfg.validate()?;
        let a_init = init::Init::Randn {
            mean: 0.0,
            stdev: 0.02,
        };
        let a_w = vb
            .pp("A")
            .get_with_hints((cfg.rank, in_f), "weight", a_init)?;
        let b_w = vb
            .pp("B")
            .get_with_hints((out_f, cfg.rank), "weight", init::Init::Const(0.0))?;
        Ok(Self {
            a: Linear::new(a_w, None),
            b: Linear::new(b_w, None),
            scaling: cfg.scaling(),
        })
    }

    /// Constructs a LoRA adapter from explicit `A` (`[rank, in]`) and `B` (`[out, rank]`) weights.
    pub fn from_weights(a_weight: Tensor, b_weight: Tensor, scaling: f64) -> Result<Self> {
        let (rank_a, _) = a_weight.dims2()?;
        let (_, rank_b) = b_weight.dims2()?;
        if rank_a == 0 || rank_a != rank_b {
            return Err(ModelError::InvalidShape {
                expected: format!("B dim1 == A dim0 ({rank_a}) > 0"),
                actual: format!("A rank {rank_a}, B rank {rank_b}"),
            });
        }
        if !scaling.is_finite() {
            return Err(ModelError::InvalidConfig(
                "LoRA scaling must be finite".into(),
            ));
        }
        Ok(Self {
            a: Linear::new(a_weight, None),
            b: Linear::new(b_weight, None),
            scaling,
        })
    }

    /// Returns the low-rank projection `A` weight (`[rank, in_features]`).
    pub fn a_weight(&self) -> &Tensor {
        self.a.weight()
    }

    /// Returns the up-projection `B` weight (`[out_features, rank]`).
    pub fn b_weight(&self) -> &Tensor {
        self.b.weight()
    }

    /// Returns the scalar multiplier `alpha / rank`.
    pub fn scaling(&self) -> f64 {
        self.scaling
    }
}

/// Linear layer with an optional attached [`LoraAdapter`].
#[derive(Debug, Clone)]
pub struct LoraLinear {
    pub(crate) base: Linear,
    pub(crate) lora: Option<LoraAdapter>,
}

impl LoraLinear {
    /// Loads a bias-free linear layer from `vb` without a LoRA adapter.
    pub fn load_no_bias(in_dim: usize, out_dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            base: linear_no_bias(in_dim, out_dim, vb)?,
            lora: None,
        })
    }

    /// Returns a reference to the underlying base [`Linear`] projection.
    pub fn base(&self) -> &Linear {
        &self.base
    }

    /// Returns the attached [`LoraAdapter`], if any.
    pub fn lora(&self) -> Option<&LoraAdapter> {
        self.lora.as_ref()
    }

    /// Returns `(out_features, in_features)` of the underlying weight matrix.
    pub fn dims(&self) -> Result<(usize, usize)> {
        Ok(self.base.weight().dims2()?)
    }

    /// Attaches a freshly initialized [`LoraAdapter`] under `<vb>.lora.{A,B}.weight`.
    pub fn attach_lora(&mut self, config: &LoraConfig, vb: VarBuilder) -> Result<()> {
        let (out_f, in_f) = self.dims()?;
        self.lora = Some(LoraAdapter::new(in_f, out_f, config, vb.pp("lora"))?);
        Ok(())
    }

    /// Replaces the attached [`LoraAdapter`] directly.
    pub fn set_lora(&mut self, adapter: Option<LoraAdapter>) {
        self.lora = adapter;
    }

    /// Computes `base(x) + lora(x)` when an adapter is attached, otherwise `base(x)`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(<Self as Module>::forward(self, x)?)
    }
}

impl Module for LoraLinear {
    fn forward(&self, xs: &Tensor) -> candle_core::Result<Tensor> {
        let out = self.base.forward(xs)?;
        match &self.lora {
            Some(lora) => out + (lora.b.forward(&lora.a.forward(xs)?)? * lora.scaling)?,
            None => Ok(out),
        }
    }
}

pub(crate) fn apply_lora_vb(
    model: &mut RustralModel,
    cfg: &LoraConfig,
    vb: VarBuilder,
) -> Result<usize> {
    cfg.validate()?;
    let mut count = 0usize;
    model.visit_linears_mut(&mut |name, linear| {
        let (out_f, in_f) = linear.dims()?;
        if in_f == out_f {
            linear.attach_lora(cfg, vb.pp(&name))?;
            count += 1;
        }
        Ok(())
    })?;
    Ok(count)
}

pub(crate) fn collect_lora_tensors(
    model: &RustralModel,
    weight_dtype: Option<DType>,
) -> Result<HashMap<String, Tensor>> {
    let mut out = HashMap::new();
    model.visit_linears(&mut |name, linear| {
        if let Some(lora) = linear.lora() {
            let mut a = lora.a_weight().to_device(&Device::Cpu)?;
            let mut b = lora.b_weight().to_device(&Device::Cpu)?;
            if let Some(dt) = weight_dtype {
                a = a.to_dtype(dt)?;
                b = b.to_dtype(dt)?;
            }
            out.insert(format!("{name}.lora.A.weight"), a);
            out.insert(format!("{name}.lora.B.weight"), b);
            out.insert(
                format!("{name}.lora.scaling"),
                Tensor::new(lora.scaling() as f32, &Device::Cpu)?,
            );
        }
        Ok(())
    })?;
    Ok(out)
}

/// Attaches LoRA adapters to every square (`in_features == out_features`) linear layer in `model`.
pub fn apply_lora(
    model: &mut RustralModel,
    config: &LoraConfig,
    lora_varmap: &VarMap,
    dtype: DType,
) -> Result<usize> {
    apply_lora_vb(
        model,
        config,
        VarBuilder::from_varmap(lora_varmap, dtype, model.device()),
    )
}

/// Saves all attached LoRA weights from `model` to a safetensors file at `path`.
pub fn save_lora(model: &RustralModel, path: impl AsRef<Path>) -> Result<()> {
    let tensors = model.lora_tensors(None)?;
    if tensors.is_empty() {
        return Err(ModelError::InvalidInput(
            "model has no LoRA adapters attached".into(),
        ));
    }
    candle_core::safetensors::save(&tensors, path)?;
    Ok(())
}

/// Loads LoRA weights from a safetensors file into `model`, registering trainable `Var`s in
/// `lora_varmap`.
pub fn load_lora(
    model: &mut RustralModel,
    path: impl AsRef<Path>,
    lora_varmap: &VarMap,
    dtype: DType,
) -> Result<usize> {
    let loaded = candle_core::safetensors::load(path, model.device())?;
    let mut loaded_count = 0usize;
    let mut data = lora_varmap
        .data()
        .lock()
        .map_err(|_| ModelError::InvalidInput("lora VarMap mutex poisoned".into()))?;

    model.visit_linears_mut(&mut |name, linear| {
        let (a_key, b_key, s_key) = (
            format!("{name}.lora.A.weight"),
            format!("{name}.lora.B.weight"),
            format!("{name}.lora.scaling"),
        );
        match (loaded.get(&a_key), loaded.get(&b_key)) {
            (Some(a_raw), Some(b_raw)) => {
                let (a_t, b_t) = (a_raw.to_dtype(dtype)?, b_raw.to_dtype(dtype)?);
                let ((r_a, in_f), (out_f, r_b)) = (a_t.dims2()?, b_t.dims2()?);
                let (exp_out, exp_in) = linear.dims()?;
                if in_f != exp_in || out_f != exp_out {
                    return Err(ModelError::InvalidShape {
                        expected: format!("A:[r,{exp_in}], B:[{exp_out},r]"),
                        actual: format!("A:[{r_a},{in_f}], B:[{out_f},{r_b}]"),
                    });
                }
                let scaling = read_scaling(loaded.get(&s_key), &s_key)?;
                let a_var = upsert_var(&mut data, a_key, &a_t)?;
                let b_var = upsert_var(&mut data, b_key, &b_t)?;
                linear.set_lora(Some(LoraAdapter::from_weights(
                    a_var.as_tensor().clone(),
                    b_var.as_tensor().clone(),
                    scaling,
                )?));
                loaded_count += 1;
                Ok(())
            }
            (None, None) => Ok(()),
            _ => Err(ModelError::InvalidInput(format!(
                "incomplete LoRA pair for '{name}'"
            ))),
        }
    })?;

    if loaded_count == 0 {
        return Err(ModelError::InvalidInput(
            "no matching LoRA weights found".into(),
        ));
    }
    Ok(loaded_count)
}

/// Merges `lora` adapter weights into `base` weights (`W_merged = W + scaling * (B @ A)`).
pub fn merge_lora(
    base: &HashMap<String, Tensor>,
    lora: &HashMap<String, Tensor>,
) -> Result<HashMap<String, Tensor>> {
    let mut merged: HashMap<String, Tensor> = base
        .iter()
        .filter(|(k, _)| !k.contains(".lora."))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();

    let modules: BTreeSet<String> = lora
        .keys()
        .filter_map(|k| {
            k.strip_suffix(".lora.A.weight")
                .or_else(|| k.strip_suffix(".lora.B.weight"))
        })
        .map(str::to_owned)
        .collect();
    if modules.is_empty() {
        return Err(ModelError::InvalidInput(
            "LoRA map contains no '*.lora.{A,B}.weight' keys".into(),
        ));
    }

    for module in modules {
        let a = require_tensor(lora, &format!("{module}.lora.A.weight"))?;
        let b = require_tensor(lora, &format!("{module}.lora.B.weight"))?;
        let w_key = format!("{module}.weight");
        let base_w = require_tensor(&merged, &w_key)?;
        let s_key = format!("{module}.lora.scaling");
        let scaling = read_scaling(lora.get(&s_key), &s_key)?;
        let delta = (b.to_dtype(DType::F32)?.matmul(&a.to_dtype(DType::F32)?)? * scaling)?;
        let w_f32 = base_w.to_dtype(DType::F32)?;
        if delta.dims() != w_f32.dims() {
            return Err(ModelError::InvalidShape {
                expected: format!("{:?}", w_f32.dims()),
                actual: format!("{:?}", delta.dims()),
            });
        }
        merged.insert(w_key, (w_f32 + delta)?.to_dtype(base_w.dtype())?);
    }
    Ok(merged)
}

/// Loads `base_path` and `lora_path` safetensors on CPU, merges them, and writes plain weights to
/// `out_path`.
pub fn merge_lora_files(
    base_path: impl AsRef<Path>,
    lora_path: impl AsRef<Path>,
    out_path: impl AsRef<Path>,
) -> Result<()> {
    let base = candle_core::safetensors::load(base_path, &Device::Cpu)?;
    let lora = candle_core::safetensors::load(lora_path, &Device::Cpu)?;
    let merged = merge_lora(&base, &lora)?;
    candle_core::safetensors::save(&merged, out_path)?;
    Ok(())
}

fn require_tensor<'a>(map: &'a HashMap<String, Tensor>, key: &str) -> Result<&'a Tensor> {
    map.get(key)
        .ok_or_else(|| ModelError::InvalidInput(format!("missing tensor '{key}'")))
}

fn upsert_var(data: &mut HashMap<String, Var>, key: String, value: &Tensor) -> Result<Var> {
    if let Some(existing) = data.get(&key) {
        existing.set(value)?;
        Ok(existing.clone())
    } else {
        let var = Var::from_tensor(value)?;
        data.insert(key, var.clone());
        Ok(var)
    }
}

fn read_scaling(tensor: Option<&Tensor>, key: &str) -> Result<f64> {
    let Some(t) = tensor else {
        return Ok(1.0);
    };
    let vals = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    vals.first()
        .map(|&v| v as f64)
        .ok_or_else(|| ModelError::InvalidInput(format!("empty scaling tensor '{key}'")))
}
