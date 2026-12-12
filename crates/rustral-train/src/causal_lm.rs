//! Default causal language modeling [`StepObjective`] used by `pretrain`, `sft`, and `lora`.

use candle_core::{DType, Device, Tensor};
use rustral_data::TrainBatch;
use rustral_model::{causal_lm_loss, RustralModel};

use crate::config::{StepLoss, StepObjective};
use crate::error::{Result, TrainError};
use crate::profiler::{StepPhaseTimings, TrainProfiler};

/// Default causal language modeling objective used by `pretrain`, `sft`, and `lora`.
#[derive(Default)]
pub(crate) struct CausalLmObjective {
    checkpoint: Option<rustral_model::activation_checkpoint::CheckpointTape>,
}

impl CausalLmObjective {
    fn forward(
        &mut self,
        model: &RustralModel,
        ids: &Tensor,
    ) -> Result<rustral_model::ModelOutput> {
        self.checkpoint = None;
        if rustral_model::activation_checkpoint::enabled() {
            let (out, tape) = model.forward_checkpointed(ids, None)?;
            self.checkpoint = Some(tape);
            Ok(out)
        } else {
            Ok(model.forward(ids, None, None, true)?)
        }
    }
}

impl StepObjective for CausalLmObjective {
    fn backward(&mut self, loss: &Tensor) -> Result<candle_core::backprop::GradStore> {
        match self.checkpoint.take() {
            Some(tape) => Ok(tape.backward(loss)?),
            None => Ok(loss.backward()?),
        }
    }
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
        let out = self.forward(model, &input_ids)?;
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
        self.checkpoint = None;
        let out = if capture_ops && !rustral_model::activation_checkpoint::enabled() {
            let (out, bd) = model.forward_profiled(&input_ids, None, None, true)?;
            profiler.log_layer_breakdown(next_step, &bd);
            out
        } else {
            self.forward(model, &input_ids)?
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
