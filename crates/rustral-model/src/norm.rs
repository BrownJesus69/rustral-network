//! Root Mean Square Layer Normalization (RMSNorm).

use candle_core::{DType, Tensor, D};
use candle_nn::{Init, VarBuilder};

use crate::error::Result;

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

    /// Applies RMSNorm along the last dimension.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig_dtype = x.dtype();
        let x_f32 = x.to_dtype(DType::F32)?;
        let variance = x_f32.sqr()?.mean_keepdim(D::Minus1)?;
        let denom = (variance + self.eps)?.sqrt()?;
        let normed = x_f32.broadcast_div(&denom)?;
        let weight_f32 = self.weight.to_dtype(DType::F32)?;
        let scaled = normed.broadcast_mul(&weight_f32)?;
        Ok(scaled.to_dtype(orig_dtype)?)
    }
}
