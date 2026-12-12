//! Direct Preference Optimization (DPO) trainer and batch sources running through [`TrainLoop`].

use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};
use candle_nn::VarMap;
use rustral_data::TrainBatch;
use rustral_model::{RustralConfig, RustralModel};
use tracing::warn;

use crate::batch_source::TrainBatchSource;
use crate::config::{StepLoss, StepObjective, TrainConfig, TrainHooks, TrainReport, TrainState};
use crate::device::TrainDType;
use crate::error::{Result, TrainError};
use crate::init::build_frozen_model;
use crate::logprob::{token_logprobs, DEFAULT_LOGPROB_CHUNK};
use crate::trainer::TrainLoop;

pub use crate::posttrain_source::{DpoBatchSource, FixedDpoBatchSource};

/// Hyperparameters for Direct Preference Optimization.
#[derive(Debug, Clone)]
pub struct DpoTrainerConfig {
    /// Inverse temperature `beta` scaling the preference log-ratio margin (default `0.1`).
    pub beta: f64,
    /// Sequence chunk size for [`token_logprobs`] (default `256`).
    pub chunk_size: usize,
    /// Optional explicit reference model weights path (defaults to policy init / `from_weight`).
    pub ref_weight: Option<PathBuf>,
    /// Optional dtype for caching per-batch frozen reference sequence logprobs (e.g. `bf16`).
    pub ref_cache_dtype: Option<TrainDType>,
}

impl Default for DpoTrainerConfig {
    fn default() -> Self {
        Self {
            beta: 0.1,
            chunk_size: DEFAULT_LOGPROB_CHUNK,
            ref_weight: None,
            ref_cache_dtype: None,
        }
    }
}

impl DpoTrainerConfig {
    /// Validates DPO hyperparameters.
    pub fn validate(&self) -> Result<()> {
        if !self.beta.is_finite() || self.beta <= 0.0 {
            return Err(TrainError::InvalidConfig(
                "DPO beta must be finite and > 0".to_string(),
            ));
        }
        if self.chunk_size == 0 {
            return Err(TrainError::InvalidConfig(
                "DPO chunk_size must be >= 1".to_string(),
            ));
        }
        Ok(())
    }
}

/// Output of [`dpo_loss`] and [`dpo_loss_from_seq_logprobs`].
#[derive(Debug)]
pub struct DpoLossOutput {
    /// Differentiable mean DPO loss `-mean(logsigmoid(beta * ((pi_c - pi_r) - (ref_c - ref_r))))`.
    pub loss: Tensor,
    /// Mean preference margin `mean((pi_c - pi_r) - (ref_c - ref_r))`.
    pub chosen_margin: f32,
    /// Mean raw policy log-ratio `mean(pi_c - pi_r)`.
    pub policy_margin: f32,
}

/// Computes DPO loss from per-token log-probabilities `[2*B, T]` and response mask `[2*B, T]`.
///
/// The first `B` rows are `chosen` and the remaining `B` rows are `rejected`, matching the
/// reference `train_dpo.py::dpo_loss` layout.
pub fn dpo_loss(
    ref_log_probs: &Tensor,
    policy_log_probs: &Tensor,
    mask: &Tensor,
    beta: f64,
) -> Result<DpoLossOutput> {
    let mask_f32 = mask.to_dtype(DType::F32)?;
    let ref_seq = (ref_log_probs.to_dtype(DType::F32)?.detach() * &mask_f32)?.sum(1)?;
    let pol_seq = (policy_log_probs.to_dtype(DType::F32)? * &mask_f32)?.sum(1)?;
    dpo_loss_from_seq_logprobs(&ref_seq, &pol_seq, beta)
}

/// Computes DPO loss from sequence-summed log-probabilities `[2*B]`.
pub fn dpo_loss_from_seq_logprobs(
    ref_seq_logps: &Tensor,
    policy_seq_logps: &Tensor,
    beta: f64,
) -> Result<DpoLossOutput> {
    let total_rows = ref_seq_logps.dim(0)?;
    if total_rows == 0 || total_rows % 2 != 0 || policy_seq_logps.dim(0)? != total_rows {
        return Err(TrainError::InvalidConfig(format!(
            "DPO sequence logprobs must have matching even batch size, got ref={total_rows}, policy={}",
            policy_seq_logps.dim(0)?
        )));
    }
    let half = total_rows / 2;
    let chosen_ref = ref_seq_logps.narrow(0, 0, half)?;
    let reject_ref = ref_seq_logps.narrow(0, half, half)?;
    let chosen_pol = policy_seq_logps.narrow(0, 0, half)?;
    let reject_pol = policy_seq_logps.narrow(0, half, half)?;

    let pi_logratios = (chosen_pol - reject_pol)?;
    let ref_logratios = (chosen_ref - reject_ref)?;
    let margin = (&pi_logratios - &ref_logratios)?;
    let scaled = (&margin * beta)?;

    // Numerically stable -logsigmoid(z) with exact derivative -0.5 at z == 0.
    let zero = Tensor::zeros_like(&scaled)?;
    let is_pos = scaled.ge(&zero)?;
    let safe_pos = is_pos.where_cond(&scaled, &zero)?;
    let safe_neg = is_pos.where_cond(&zero, &scaled)?;
    let pos_branch = (safe_pos.neg()?.exp()? + 1.0)?.log()?;
    let neg_branch = (safe_neg.neg()? + (safe_neg.exp()? + 1.0)?.log()?)?;
    let per_pair = is_pos.where_cond(&pos_branch, &neg_branch)?;
    let loss = per_pair.mean_all()?;

    let chosen_margin = margin
        .mean_all()?
        .to_dtype(DType::F32)?
        .to_scalar::<f32>()?;
    let policy_margin = pi_logratios
        .mean_all()?
        .to_dtype(DType::F32)?
        .to_scalar::<f32>()?;

    Ok(DpoLossOutput {
        loss,
        chosen_margin,
        policy_margin,
    })
}

/// [`StepObjective`] implementing Direct Preference Optimization with a frozen reference model
/// and chunked log-probability computation.
pub struct DpoObjective {
    cfg: DpoTrainerConfig,
    model_cfg: RustralConfig,
    default_from_weight: Option<PathBuf>,
    seed: u64,
    ref_model: Option<RustralModel>,
    ref_cache: HashMap<u64, Tensor>,
    cache_dtype: Option<DType>,
    /// Per-micro-batch chosen-over-rejected preference margins recorded during training.
    pub margin_history: Vec<f32>,
}

impl DpoObjective {
    /// Creates a new [`DpoObjective`] for `train_config` and `dpo_config`.
    pub fn new(train_config: &TrainConfig, dpo_config: DpoTrainerConfig) -> Result<Self> {
        dpo_config.validate()?;
        Ok(Self {
            cfg: dpo_config,
            model_cfg: train_config.model_config.clone(),
            default_from_weight: train_config.from_weight.clone(),
            seed: train_config.seed,
            ref_model: None,
            ref_cache: HashMap::new(),
            cache_dtype: None,
            margin_history: Vec::new(),
        })
    }

    fn resolve_cache_dtype(requested: Option<TrainDType>) -> Option<DType> {
        let dt = requested?;
        let target = dt.to_candle();
        let probe = Tensor::zeros((1,), DType::F32, &Device::Cpu)
            .and_then(|t| t.to_dtype(target))
            .and_then(|t| t.to_dtype(DType::F32));
        match probe {
            Ok(_) => Some(target),
            Err(err) => {
                warn!(
                    "ref-cache dtype '{}' unsupported on CPU ({err}); falling back to f32 cache",
                    dt.as_str()
                );
                Some(DType::F32)
            }
        }
    }

    fn ref_seq_logprobs(
        &mut self,
        x: &Tensor,
        y: &Tensor,
        mask: &Tensor,
        device: &Device,
    ) -> Result<Tensor> {
        let cache_key = if self.cache_dtype.is_some() {
            Some(hash_batch_tensors(x, y, mask)?)
        } else {
            None
        };
        if let Some(key) = cache_key {
            if let Some(cached) = self.ref_cache.get(&key) {
                return Ok(cached.to_device(device)?.to_dtype(DType::F32)?);
            }
        }

        let ref_model = self.ref_model.as_ref().ok_or_else(|| {
            TrainError::InvalidConfig("DpoObjective::on_init was not called".to_string())
        })?;
        let ref_hidden = ref_model
            .forward_hidden(x, None, None, false)?
            .hidden
            .detach();
        let ref_tok = token_logprobs(
            &ref_hidden,
            Some(ref_model.lm_head()),
            y,
            self.cfg.chunk_size,
        )?
        .detach();
        let ref_seq = (ref_tok * mask)?.sum(1)?.detach();

        if let (Some(key), Some(store_dt)) = (cache_key, self.cache_dtype) {
            let stored = ref_seq.to_device(&Device::Cpu)?.to_dtype(store_dt)?;
            self.ref_cache.insert(key, stored);
        }
        Ok(ref_seq)
    }
}

impl StepObjective for DpoObjective {
    fn on_init(
        &mut self,
        _model: &RustralModel,
        varmap: &VarMap,
        dtype: DType,
        device: &Device,
    ) -> Result<()> {
        let weight_path = self
            .cfg
            .ref_weight
            .as_deref()
            .or(self.default_from_weight.as_deref());
        let ref_model = build_frozen_model(
            &self.model_cfg,
            weight_path,
            Some(varmap),
            self.seed,
            dtype,
            device,
        )?;
        self.ref_model = Some(ref_model);
        self.cache_dtype = Self::resolve_cache_dtype(self.cfg.ref_cache_dtype);
        Ok(())
    }

    fn compute_loss(
        &mut self,
        model: &RustralModel,
        batch: &TrainBatch,
        device: &Device,
        _next_step: usize,
    ) -> Result<StepLoss> {
        let TrainBatch::Dpo(dpo) = batch else {
            return Err(TrainError::InvalidConfig(
                "DpoObjective requires TrainBatch::Dpo".to_string(),
            ));
        };
        let (bsz, seq_len) = dpo.dims()?;
        let x = Tensor::cat(&[&dpo.x_chosen, &dpo.x_rejected], 0)?.to_device(device)?;
        let y = Tensor::cat(&[&dpo.y_chosen, &dpo.y_rejected], 0)?.to_device(device)?;
        let mask = Tensor::cat(&[&dpo.mask_chosen, &dpo.mask_rejected], 0)?
            .to_device(device)?
            .to_dtype(DType::F32)?;

        let ref_seq = self.ref_seq_logprobs(&x, &y, &mask, device)?;
        let out = model.forward_hidden(&x, None, None, true)?;
        let pol_tok = token_logprobs(&out.hidden, Some(model.lm_head()), &y, self.cfg.chunk_size)?;
        let pol_seq = (pol_tok * &mask)?.sum(1)?;

        let dpo_out = dpo_loss_from_seq_logprobs(&ref_seq, &pol_seq, self.cfg.beta)?;
        self.margin_history.push(dpo_out.chosen_margin);

        let aux_val = out.aux_loss.to_dtype(DType::F32)?.to_scalar::<f32>()?;
        let total = (dpo_out.loss + &out.aux_loss)?;
        Ok(StepLoss {
            loss: total,
            aux_loss: aux_val,
            num_tokens: 2 * bsz * seq_len,
            metrics: vec![("dpo_margin", dpo_out.chosen_margin)],
        })
    }
}

/// Runs DPO training through the shared [`TrainLoop`], returning `(report, state, margin_history)`.
pub fn run_dpo(
    train_config: &TrainConfig,
    dpo_config: DpoTrainerConfig,
    source: &dyn TrainBatchSource,
    hooks: &mut TrainHooks,
) -> Result<(TrainReport, TrainState, Vec<f32>)> {
    let mut objective = DpoObjective::new(train_config, dpo_config)?;
    let (report, state) = TrainLoop::run_objective(train_config, source, &mut objective, hooks)?;
    Ok((report, state, objective.margin_history))
}

fn hash_batch_tensors(x: &Tensor, y: &Tensor, mask: &Tensor) -> Result<u64> {
    let mut hasher = DefaultHasher::new();
    x.dims().hash(&mut hasher);
    let xv: Vec<i64> = x
        .to_device(&Device::Cpu)?
        .to_dtype(DType::I64)?
        .flatten_all()?
        .to_vec1()?;
    let yv: Vec<i64> = y
        .to_device(&Device::Cpu)?
        .to_dtype(DType::I64)?
        .flatten_all()?
        .to_vec1()?;
    let mv: Vec<f32> = mask
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1()?;
    xv.hash(&mut hasher);
    yv.hash(&mut hasher);
    for v in mv {
        v.to_bits().hash(&mut hasher);
    }
    Ok(hasher.finish())
}
