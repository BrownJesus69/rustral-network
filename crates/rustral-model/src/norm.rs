//! Root Mean Square Layer Normalization (RMSNorm).

use candle_core::{DType, Tensor, D};
use candle_nn::{Init, VarBuilder};

use crate::error::Result;

thread_local! { static REFERENCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

pub(crate) fn with_reference<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            REFERENCE.set(self.0);
        }
    }
    let _restore = Restore(REFERENCE.replace(true));
    f()
}

/// RMSNorm layer that computes normalization in `f32` and casts back to the input dtype.
#[derive(Debug, Clone)]
pub struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    /// Constructs an `RmsNorm` layer from a [`VarBuilder`], loading parameter `"weight"`.
    pub fn load(dim: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let weight = vb.get_with_hints(dim, "weight", Init::Const(1.0))?;
        Ok(Self { weight, eps })
    }

    /// Constructs an `RmsNorm` layer directly from an existing weight tensor.
    pub fn new(weight: Tensor, eps: f64) -> Self {
        Self { weight, eps }
    }

    /// Returns a reference to the learned scale weight tensor.
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub(crate) fn eps(&self) -> f64 {
        self.eps
    }

    /// Applies RMSNorm along the last dimension.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if crate::fused::enabled(x) {
            return Ok(crate::fused::rms_norm(x, &self.weight, self.eps)?);
        }
        let orig_dtype = x.dtype();
        // `candle_nn::ops::rms_norm` accumulates in f32 without autograd backward support, so
        // use it only when neither input nor weight tracks autograd ops.
        if !x.track_op() && !self.weight.track_op() && !REFERENCE.get() {
            if orig_dtype == DType::F32 && self.weight.dtype() == DType::F32 {
                let x_c = x.contiguous()?;
                let w_c = self.weight.contiguous()?;
                return Ok(candle_nn::ops::rms_norm(&x_c, &w_c, self.eps as f32)?);
            }
            if matches!(orig_dtype, DType::F16 | DType::BF16) {
                let x_f32 = x.to_dtype(DType::F32)?.contiguous()?;
                let w_f32 = self.weight.to_dtype(DType::F32)?.contiguous()?;
                let scaled = candle_nn::ops::rms_norm(&x_f32, &w_f32, self.eps as f32)?;
                return Ok(scaled.to_dtype(orig_dtype)?);
            }
        }
        let x_f32 = x.to_dtype(DType::F32)?;
        let variance = x_f32.sqr()?.mean_keepdim(D::Minus1)?;
        let denom = (variance + self.eps)?.sqrt()?;
        let normed = x_f32.broadcast_div(&denom)?;
        let weight_f32 = self.weight.to_dtype(DType::F32)?;
        let scaled = normed.broadcast_mul(&weight_f32)?;
        Ok(scaled.to_dtype(orig_dtype)?)
    }
}
