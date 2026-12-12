//! Causal language modeling cross-entropy loss with `ignore_index = -100`.

use candle_core::{DType, Tensor, D};
use candle_nn::ops::log_softmax;

use crate::error::{ModelError, Result};

/// Label value excluded from cross-entropy loss averaging.
pub const IGNORE_INDEX: i64 = -100;

/// Computes next-token causal LM cross-entropy loss over shifted `(logits[:, :-1], labels[:, 1:])`.
///
/// Positions where `labels == -100` are ignored, and the loss is averaged over the remaining valid
/// tokens. If there are zero valid tokens (or `seq_len < 2`), returns a finite scalar `0.0` that
/// stays connected to `logits` in the autograd graph so `.backward()` produces finite zero
/// gradients rather than `NaN` (fixes upstream #887 follow-on NaN).
pub fn causal_lm_loss(logits: &Tensor, labels: &Tensor) -> Result<Tensor> {
    let (bsz, seq_len, vocab_size) = logits.dims3()?;
    let (label_b, label_t) = labels.dims2()?;
    if bsz != label_b || seq_len != label_t {
        return Err(ModelError::InvalidShape {
            expected: format!("labels [{bsz}, {seq_len}]"),
            actual: format!("labels [{label_b}, {label_t}]"),
        });
    }

    let device = logits.device();
    if seq_len < 2 || bsz == 0 {
        let zero = Tensor::zeros((), DType::F32, device)?;
        return Ok(logits.to_dtype(DType::F32)?.sum_all()?.mul(&zero)?);
    }

    let shift_len = seq_len - 1;
    let n = bsz * shift_len;
    let shift_labels = labels
        .narrow(1, 1, shift_len)?
        .contiguous()?
        .reshape(n)?
        .to_dtype(DType::I64)?;

    let labels_vec: Vec<i64> = shift_labels.to_vec1()?;
    let mut safe_indices = Vec::with_capacity(n);
    let mut valid_mask = Vec::with_capacity(n);
    let mut valid_count = 0usize;

    for label in labels_vec {
        if label == IGNORE_INDEX {
            safe_indices.push(0_u32);
            valid_mask.push(0.0_f32);
        } else if label >= 0 && (label as usize) < vocab_size {
            safe_indices.push(label as u32);
            valid_mask.push(1.0_f32);
            valid_count += 1;
        } else {
            return Err(ModelError::InvalidInput(format!(
                "label {label} is out of range for vocab_size {vocab_size} (and != {IGNORE_INDEX})"
            )));
        }
    }

    if crate::fused::enabled(logits) && vocab_size > 0 {
        return Ok(crate::fused::cross_entropy(logits, labels, valid_count)?);
    }
    let shift_logits = logits
        .to_dtype(DType::F32)?
        .narrow(1, 0, shift_len)?
        .contiguous()?
        .reshape((n, vocab_size))?;
    if valid_count == 0 {
        let zero = Tensor::zeros((), DType::F32, device)?;
        return Ok(shift_logits.sum_all()?.mul(&zero)?);
    }

    let log_probs = log_softmax(&shift_logits, D::Minus1)?;
    let idx_tensor = Tensor::from_vec(safe_indices, (n, 1), device)?;
    let mask_tensor = Tensor::from_vec(valid_mask, n, device)?;

    let gathered = log_probs.gather(&idx_tensor, 1)?.squeeze(1)?;
    let masked_nll = (gathered.neg()? * mask_tensor)?;
    let loss = (masked_nll.sum_all()? / (valid_count as f64))?;
    Ok(loss)
}

#[cfg(test)]
mod tests {
    use candle_core::{Device, Var};

    use super::*;

    #[test]
    fn all_ignored_labels_returns_zero_and_finite_backward() {
        let device = Device::Cpu;
        let logits_var = Var::new(&[[[0.2_f32, -0.5, 1.1], [0.4, 0.3, -0.2]]], &device).unwrap();
        let labels = Tensor::new(&[[-100_i64, -100_i64]], &device).unwrap();

        let loss = causal_lm_loss(logits_var.as_tensor(), &labels).unwrap();
        let val: f32 = loss.to_scalar().unwrap();
        assert_eq!(val, 0.0);
        assert!(val.is_finite());

        let grads = loss.backward().unwrap();
        let grad = grads
            .get(logits_var.as_tensor())
            .expect("loss must remain attached to logits graph");
        let grad_vals: Vec<f32> = grad.flatten_all().unwrap().to_vec1().unwrap();
        assert!(grad_vals.iter().all(|g| g.is_finite() && *g == 0.0));
    }
}
