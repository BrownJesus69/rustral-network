//! Default causal language modeling [`StepObjective`] used by `pretrain`, `sft`, and `lora`.

use candle_core::{DType, Device};
use rustral_data::TrainBatch;
use rustral_model::{causal_lm_loss, RustralModel};

use crate::config::{StepLoss, StepObjective};
use crate::error::{Result, TrainError};
use crate::profiler::{StepPhaseTimings, TrainProfiler};

/// Default causal language modeling objective used by `pretrain`, `sft`, and `lora`.
pub(crate) struct CausalLmObjective;

impl StepObjective for CausalLmObjective {
    fn compute_loss(
        &mut self,
        model: &RustralModel,
        batch: &TrainBatch,
        device: &Device,
        _next_step: usize,
    ) -> Result<StepLoss> {
        let TrainBatch::Lm(lm_batch) = batch else {
            return Err(TrainError::InvalidConfig(
                "CausalLmObjective requires TrainBatch::Lm".to_string(),
            ));
        };
        let (bsz, seq_len) = lm_batch.dims()?;
        let input_ids = lm_batch.input_ids.to_device(device)?;
        let labels = lm_batch.labels.to_device(device)?;
        let out = model.forward(&input_ids, None, None, true)?;
        let lm_loss = causal_lm_loss(&out.logits, &labels)?;
        let aux_val = out.aux_loss.to_dtype(DType::F32)?.to_scalar::<f32>()?;
        let total = (lm_loss + &out.aux_loss)?;
        Ok(StepLoss {
            loss: total,
            aux_loss: aux_val,
            num_tokens: bsz * seq_len,
            metrics: Vec::new(),
        })
    }

    fn compute_loss_profiled(
        &mut self,
        model: &RustralModel,
        batch: &TrainBatch,
        device: &Device,
        next_step: usize,
        total_steps: usize,
        profiler: &mut TrainProfiler,
        timings: &mut StepPhaseTimings,
    ) -> Result<StepLoss> {
        if !profiler.is_enabled() {
            return self.compute_loss(model, batch, device, next_step);
        }
        let TrainBatch::Lm(lm_batch) = batch else {
            return Err(TrainError::InvalidConfig(
                "CausalLmObjective requires TrainBatch::Lm".to_string(),
            ));
        };
        let (bsz, seq_len) = lm_batch.dims()?;

        profiler.sync(device)?;
        let t_h2d = profiler.start();
        let input_ids = lm_batch.input_ids.to_device(device)?;
        let labels = lm_batch.labels.to_device(device)?;
        timings.h2d_ms += profiler.finish(t_h2d, device)?;

        let capture_ops = profiler.should_capture_layer_breakdown(next_step, total_steps);
        let t_fwd = profiler.start();
        let out = if capture_ops {
            let (out, bd) = model.forward_profiled(&input_ids, None, None, true)?;
            profiler.log_layer_breakdown(next_step, &bd);
            out
        } else {
            model.forward(&input_ids, None, None, true)?
        };
        timings.forward_ms += profiler.finish(t_fwd, device)?;

        let t_loss = profiler.start();
        let lm_loss = causal_lm_loss(&out.logits, &labels)?;
        let aux_val = out.aux_loss.to_dtype(DType::F32)?.to_scalar::<f32>()?;
        let total = (lm_loss + &out.aux_loss)?;
        timings.loss_ms += profiler.finish(t_loss, device)?;

        Ok(StepLoss {
            loss: total,
            aux_loss: aux_val,
            num_tokens: bsz * seq_len,
            metrics: Vec::new(),
        })
    }
}
