//! White-box knowledge distillation trainer running through [`TrainLoop`].
//!
//! Combines supervised cross-entropy with `T^2`-scaled KL divergence to a frozen teacher model
//! (`total = alpha * (CE + aux_loss) + (1 - alpha) * KL`), evaluated in sequence chunks so peak
//! vocabulary-logits memory stays bounded by `B * chunk * V`.

use std::path::PathBuf;

use candle_core::{DType, Device, Module, Tensor, D};
use candle_nn::ops::log_softmax;
use candle_nn::{Linear, VarMap};
use rustral_data::{TrainBatch, IGNORE_INDEX};
use rustral_model::{RustralConfig, RustralModel};

use crate::batch_source::{BatchSource, LmBatchSourceAdapter};
use crate::config::{StepLoss, StepObjective, TrainConfig, TrainHooks, TrainReport, TrainState};
use crate::error::{Result, TrainError};
use crate::init::build_frozen_model;
use crate::logprob::{LogitsProjector, DEFAULT_LOGPROB_CHUNK};
use crate::trainer::TrainLoop;

/// Hyperparameters for white-box knowledge distillation.
#[derive(Debug, Clone)]
pub struct DistillTrainerConfig {
    /// Frozen teacher model architecture (may differ in width/depth/MoE, must share `vocab_size`).
    pub teacher_config: RustralConfig,
    /// Optional safetensors weights file for the frozen teacher model.
    pub teacher_weight: Option<PathBuf>,
    /// Interpolation weight between student CE and teacher KL (`alpha * CE + (1 - alpha) * KL`).
    pub alpha: f64,
    /// Softmax distillation temperature `T` (KL term is scaled by `T^2`, default `1.5`).
    pub temperature: f64,
    /// Sequence chunk size for chunked logits projection (default `256`).
    pub chunk_size: usize,
    /// Seed used when initializing an unweighted teacher for synthetic tests.
    pub teacher_seed: u64,
}

impl DistillTrainerConfig {
    /// Creates a distillation config with reference defaults (`alpha = 0.5`, `temperature = 1.5`).
    pub fn new(teacher_config: RustralConfig) -> Self {
        Self {
            teacher_config,
            teacher_weight: None,
            alpha: 0.5,
            temperature: 1.5,
            chunk_size: DEFAULT_LOGPROB_CHUNK,
            teacher_seed: 1042,
        }
    }

    /// Validates distillation hyperparameters against `student_vocab_size`.
    pub fn validate(&self, student_vocab_size: usize) -> Result<()> {
        self.teacher_config.validate()?;
        if self.teacher_config.vocab_size != student_vocab_size {
            return Err(TrainError::InvalidConfig(format!(
                "teacher vocab_size ({}) must equal student vocab_size ({student_vocab_size})",
                self.teacher_config.vocab_size
            )));
        }
        if !self.alpha.is_finite() || !(0.0..=1.0).contains(&self.alpha) {
            return Err(TrainError::InvalidConfig(
                "distillation alpha must be finite and in [0.0, 1.0]".to_string(),
            ));
        }
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return Err(TrainError::InvalidConfig(
                "distillation temperature must be finite and > 0".to_string(),
            ));
        }
        if self.chunk_size == 0 {
            return Err(TrainError::InvalidConfig(
                "distillation chunk_size must be >= 1".to_string(),
            ));
        }
        Ok(())
    }
}

/// Outputs returned by [`chunked_distillation_loss`].
#[derive(Debug)]
pub struct DistillLossOutput {
    /// Differentiable combined loss `alpha * CE + (1 - alpha) * KL`.
    pub total_loss: Tensor,
    /// Scalar student cross-entropy loss over supervised tokens (`0.0` if empty supervision).
    pub ce_loss: f32,
    /// Scalar `T^2`-scaled KL divergence `KL(p_teacher || p_student)` over supervised tokens.
    pub kl_loss: f32,
    /// Count of supervised tokens (`labels != -100`) included in the average.
    pub valid_tokens: usize,
}

/// Computes masked student CE and `T^2`-scaled white-box KL divergence in sequence chunks of at
/// most `chunk_size` positions so peak logits memory is `<= B * chunk_size * V`.
///
/// When there are zero supervised tokens (all labels are `-100` or `seq_len < 2`), returns a
/// finite scalar `0.0` attached to `student_hidden` so `.backward()` produces finite zero grads.
#[allow(clippy::too_many_arguments)]
pub fn chunked_distillation_loss(
    student_hidden: &Tensor,
    student_head: &Linear,
    teacher_hidden: &Tensor,
    teacher_head: &Linear,
    labels: &Tensor,
    alpha: f64,
    temperature: f64,
    chunk_size: usize,
) -> Result<DistillLossOutput> {
    if chunk_size == 0 {
        return Err(TrainError::InvalidConfig(
            "distillation chunk_size must be >= 1".to_string(),
        ));
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(TrainError::InvalidConfig(
            "distillation temperature must be finite and > 0".to_string(),
        ));
    }
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(TrainError::InvalidConfig(
            "distillation alpha must be finite and in [0.0, 1.0]".to_string(),
        ));
    }

    let (bsz, seq_len, _s_dim) = student_hidden.dims3()?;
    let (t_bsz, t_seq, _t_dim) = teacher_hidden.dims3()?;
    let (l_bsz, l_seq) = labels.dims2()?;
    if bsz != t_bsz || seq_len != t_seq || bsz != l_bsz || seq_len != l_seq {
        return Err(TrainError::InvalidConfig(format!(
            "distillation shape mismatch: student=[{bsz},{seq_len}], teacher=[{t_bsz},{t_seq}], labels=[{l_bsz},{l_seq}]"
        )));
    }

    let vocab_size = student_head.vocab_size();
    if teacher_head.vocab_size() != vocab_size {
        return Err(TrainError::InvalidConfig(format!(
            "teacher vocab ({}) != student vocab ({vocab_size})",
            teacher_head.vocab_size()
        )));
    }

    let device = student_hidden.device();
    if bsz == 0 || seq_len < 2 {
        let zero = Tensor::zeros((), DType::F32, device)?;
        let attached = student_hidden.to_dtype(DType::F32)?.sum_all()?.mul(&zero)?;
        return Ok(DistillLossOutput {
            total_loss: attached,
            ce_loss: 0.0,
            kl_loss: 0.0,
            valid_tokens: 0,
        });
    }

    let shift_len = seq_len - 1;
    let shift_labels_2d: Vec<Vec<i64>> = labels
        .narrow(1, 1, shift_len)?
        .to_device(&Device::Cpu)?
        .to_dtype(DType::I64)?
        .to_vec2()?;

    let mut total_valid = 0usize;
    for row in &shift_labels_2d {
        for &lbl in row {
            if lbl != IGNORE_INDEX {
                if lbl < 0 || (lbl as usize) >= vocab_size {
                    return Err(TrainError::InvalidConfig(format!(
                        "label {lbl} out of range for vocab_size {vocab_size}"
                    )));
                }
                total_valid += 1;
            }
        }
    }

    if total_valid == 0 {
        let zero = Tensor::zeros((), DType::F32, device)?;
        let attached = student_hidden.to_dtype(DType::F32)?.sum_all()?.mul(&zero)?;
        return Ok(DistillLossOutput {
            total_loss: attached,
            ce_loss: 0.0,
            kl_loss: 0.0,
            valid_tokens: 0,
        });
    }

    let mut ce_accum: Option<Tensor> = None;
    let mut kl_accum: Option<Tensor> = None;
    let mut start = 0usize;
    while start < shift_len {
        let len = (shift_len - start).min(chunk_size);
        let mut chunk_idx = Vec::with_capacity(bsz * len);
        let mut chunk_mask = Vec::with_capacity(bsz * len);
        let mut chunk_valid = 0usize;
        for row in &shift_labels_2d {
            for &lbl in &row[start..start + len] {
                if lbl == IGNORE_INDEX {
                    chunk_idx.push(0_u32);
                    chunk_mask.push(0.0_f32);
                } else {
                    chunk_idx.push(lbl as u32);
                    chunk_mask.push(1.0_f32);
                    chunk_valid += 1;
                }
            }
        }

        if chunk_valid > 0 {
            let s_h = student_hidden.narrow(1, start, len)?.contiguous()?;
            let t_h = teacher_hidden.narrow(1, start, len)?.contiguous()?.detach();

            let s_logits = student_head.forward(&s_h)?.to_dtype(DType::F32)?;
            let t_logits = teacher_head.forward(&t_h)?.to_dtype(DType::F32)?.detach();

            let idx_t = Tensor::from_vec(chunk_idx, (bsz, len, 1), device)?;
            let mask_t = Tensor::from_vec(chunk_mask, (bsz, len), device)?;

            // Student CE sum over supervised tokens in this chunk.
            let s_logp = log_softmax(&s_logits, D::Minus1)?;
            let gathered = s_logp.gather(&idx_t, 2)?.squeeze(2)?;
            let chunk_ce = (gathered.neg()? * &mask_t)?.sum_all()?;
            ce_accum = Some(match ce_accum {
                Some(acc) => (acc + chunk_ce)?,
                None => chunk_ce,
            });

            // Temperature-scaled KL: sum_v p_T(v) * (log p_T(v) - log p_S(v)).
            let s_scaled = (&s_logits / temperature)?;
            let t_scaled = (&t_logits / temperature)?;
            let t_logp = log_softmax(&t_scaled, D::Minus1)?.detach();
            let t_prob = t_logp.exp()?.detach();
            let s_logp_t = log_softmax(&s_scaled, D::Minus1)?;
            let kl_per_tok = (&t_prob * (&t_logp - &s_logp_t)?)?.sum(D::Minus1)?;
            let chunk_kl = (kl_per_tok * &mask_t)?.sum_all()?;
            kl_accum = Some(match kl_accum {
                Some(acc) => (acc + chunk_kl)?,
                None => chunk_kl,
            });
        }
        start += len;
    }

    let denom = total_valid as f64;
    let ce_tensor = match ce_accum {
        Some(acc) => (acc / denom)?,
        None => Tensor::zeros((), DType::F32, device)?,
    };
    let kl_tensor = match kl_accum {
        Some(acc) => ((acc / denom)? * (temperature * temperature))?,
        None => Tensor::zeros((), DType::F32, device)?,
    };

    let ce_val = ce_tensor.to_scalar::<f32>()?;
    let kl_val = kl_tensor.to_scalar::<f32>()?;
    let total_loss = ((&ce_tensor * alpha)? + (&kl_tensor * (1.0 - alpha))?)?;

    Ok(DistillLossOutput {
        total_loss,
        ce_loss: ce_val,
        kl_loss: kl_val,
        valid_tokens: total_valid,
    })
}

/// [`StepObjective`] implementing white-box distillation through [`TrainLoop`].
pub struct DistillObjective {
    cfg: DistillTrainerConfig,
    teacher: Option<RustralModel>,
    /// Per-micro-batch `(ce_loss, kl_loss)` history recorded during training.
    pub loss_components: Vec<(f32, f32)>,
}

impl DistillObjective {
    /// Creates a new [`DistillObjective`] validated against `train_config.model_config.vocab_size`.
    pub fn new(train_config: &TrainConfig, distill_cfg: DistillTrainerConfig) -> Result<Self> {
        distill_cfg.validate(train_config.model_config.vocab_size)?;
        Ok(Self {
            cfg: distill_cfg,
            teacher: None,
            loss_components: Vec::new(),
        })
    }

    /// Creates a [`DistillObjective`] with an explicitly provided frozen teacher model.
    pub fn with_teacher(
        train_config: &TrainConfig,
        distill_cfg: DistillTrainerConfig,
        teacher: RustralModel,
    ) -> Result<Self> {
        distill_cfg.validate(train_config.model_config.vocab_size)?;
        Ok(Self {
            cfg: distill_cfg,
            teacher: Some(teacher),
            loss_components: Vec::new(),
        })
    }
}

impl StepObjective for DistillObjective {
    fn on_init(
        &mut self,
        _model: &RustralModel,
        _varmap: &VarMap,
        dtype: DType,
        device: &Device,
    ) -> Result<()> {
        if self.teacher.is_none() {
            let teacher = build_frozen_model(
                &self.cfg.teacher_config,
                self.cfg.teacher_weight.as_deref(),
                None,
                self.cfg.teacher_seed,
                dtype,
                device,
            )?;
            self.teacher = Some(teacher);
        }
        Ok(())
    }

    fn compute_loss(
        &mut self,
        model: &RustralModel,
        batch: &TrainBatch,
        device: &Device,
        _next_step: usize,
    ) -> Result<StepLoss> {
        let TrainBatch::Lm(lm) = batch else {
            return Err(TrainError::InvalidConfig(
                "DistillObjective requires TrainBatch::Lm".to_string(),
            ));
        };
        let teacher = self.teacher.as_ref().ok_or_else(|| {
            TrainError::InvalidConfig("DistillObjective::on_init was not called".to_string())
        })?;
        let (bsz, seq_len) = lm.dims()?;
        let input_ids = lm.input_ids.to_device(device)?;
        let labels = lm.labels.to_device(device)?;

        let s_out = model.forward_hidden(&input_ids, None, None, true)?;
        let t_hidden = teacher
            .forward_hidden(&input_ids, None, None, false)?
            .hidden
            .detach();

        let out = chunked_distillation_loss(
            &s_out.hidden,
            model.lm_head(),
            &t_hidden,
            teacher.lm_head(),
            &labels,
            self.cfg.alpha,
            self.cfg.temperature,
            self.cfg.chunk_size,
        )?;
        self.loss_components.push((out.ce_loss, out.kl_loss));

        let aux_val = s_out.aux_loss.to_dtype(DType::F32)?.to_scalar::<f32>()?;
        let scaled_aux = (&s_out.aux_loss * self.cfg.alpha)?;
        let total = (out.total_loss + scaled_aux)?;

        Ok(StepLoss {
            loss: total,
            aux_loss: aux_val,
            num_tokens: bsz * seq_len,
            metrics: vec![("ce", out.ce_loss), ("kl", out.kl_loss)],
        })
    }
}

/// Return value of [`run_distill`]: `(report, live_state, per_microbatch_ce_kl_history)`.
pub type DistillRunResult = (TrainReport, TrainState, Vec<(f32, f32)>);

/// Runs white-box knowledge distillation through the shared [`TrainLoop`].
pub fn run_distill(
    train_config: &TrainConfig,
    distill_config: DistillTrainerConfig,
    source: &dyn BatchSource,
    hooks: &mut TrainHooks,
) -> Result<DistillRunResult> {
    let adapter = LmBatchSourceAdapter::new(source);
    let mut objective = DistillObjective::new(train_config, distill_config)?;
    let (report, state) = TrainLoop::run_objective(train_config, &adapter, &mut objective, hooks)?;
    Ok((report, state, objective.loss_components))
}
