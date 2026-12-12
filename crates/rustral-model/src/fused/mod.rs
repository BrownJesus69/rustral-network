//! Differentiable fused CUDA operations, with a reference CPU implementation.

use candle_core::{CpuStorage, DType, Device, Layout, Result, Shape, Storage, Tensor, D};
use std::cell::Cell;

#[cfg(feature = "cuda")]
mod cuda;
mod qk;
#[cfg(feature = "cuda")]
mod qk_cuda;
mod rms;
mod swiglu;
#[cfg(feature = "cuda")]
mod swiglu_cuda;
#[cfg(all(test, feature = "cuda"))]
mod tests;
mod xent;
#[cfg(feature = "cuda")]
mod xent_cuda;

thread_local! { static ENABLED: Cell<bool> = const { Cell::new(true) }; }

// The backward reduction uses one shared f32 per column (48 KiB per block).
const MAX_NORM_WIDTH: usize = 12_288;

/// Enables or disables fused operations on the calling training thread (default: enabled).
pub fn set_enabled(enabled: bool) {
    ENABLED.set(enabled);
}

pub(crate) fn enabled(x: &Tensor) -> bool {
    cfg!(feature = "cuda")
        && x.device().is_cuda()
        && matches!(x.dtype(), DType::F32 | DType::BF16 | DType::F16)
        && ENABLED.get()
}

pub(crate) fn cross_entropy(x: &Tensor, labels: &Tensor, valid: usize) -> Result<Tensor> {
    same_device(x, &[labels])?;
    x.contiguous()?
        .apply_op2(&labels.to_dtype(DType::I64)?.contiguous()?, xent::Xent)?
        .sum_all()?
        .affine(1.0 / valid.max(1) as f64, 0.0)
}

pub(crate) fn swiglu(g: &Tensor, u: &Tensor) -> Result<Tensor> {
    same_device(g, &[u])?;
    if g.shape() != u.shape() || g.dtype() != u.dtype() {
        candle_core::bail!("SwiGLU inputs must have equal shape and dtype")
    }
    g.contiguous()?.apply_op2(&u.contiguous()?, swiglu::SwiGlu)
}

pub(crate) fn qk_rope(
    x: &Tensor,
    w: &Tensor,
    eps: f64,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<Tensor> {
    same_device(x, &[w, cos, sin])?;
    let (_, t, _, d) = x.dims4()?;
    if d == 0
        || d % 2 != 0
        || w.dims() != [d]
        || cos.dims() != [t, d]
        || sin.dims() != [t, d]
        || !eps.is_finite()
        || eps < 0.0
    {
        candle_core::bail!("invalid fused QK/RoPE dimensions")
    }
    if d > MAX_NORM_WIDTH {
        let n = reference(x, w, eps)?;
        let (y, _) = crate::rope::apply_rotary_pos_emb(&n, &n, cos, sin)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        return y.transpose(1, 2)?.contiguous();
    }
    x.contiguous()?.apply_op2(
        &w.to_dtype(DType::F32)?.contiguous()?,
        qk::QkRope {
            eps,
            cos: cos.to_dtype(DType::F32)?.contiguous()?,
            sin: sin.to_dtype(DType::F32)?.contiguous()?,
        },
    )
}

pub(crate) fn rms_norm(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    same_device(x, &[w])?;
    let d = x.dim(D::Minus1)?;
    if d == 0 || w.dims() != [d] || !eps.is_finite() || eps < 0.0 {
        candle_core::bail!("invalid fused RMSNorm shape or epsilon")
    }
    if d > MAX_NORM_WIDTH {
        return reference(x, w, eps);
    }
    x.contiguous()?
        .apply_op2(&w.to_dtype(DType::F32)?.contiguous()?, rms::Rms(eps))
}

fn same_device(x: &Tensor, others: &[&Tensor]) -> Result<()> {
    if others.iter().any(|t| !x.device().same_device(t.device())) {
        candle_core::bail!("fused operands must be on the same device")
    }
    Ok(())
}

fn reference(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let r = (xf.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?;
    xf.broadcast_div(&r)?
        .broadcast_mul(&w.to_dtype(DType::F32)?)?
        .to_dtype(x.dtype())
}

fn cpu_tensor(s: &CpuStorage, l: &Layout) -> Result<Tensor> {
    let (a, b) = l
        .contiguous_offsets()
        .ok_or_else(|| candle_core::Error::Msg("fused CPU input must be contiguous".into()))?;
    match s {
        CpuStorage::F32(v) => Tensor::from_vec(v[a..b].to_vec(), l.shape(), &Device::Cpu),
        CpuStorage::BF16(v) => Tensor::from_vec(v[a..b].to_vec(), l.shape(), &Device::Cpu),
        CpuStorage::F16(v) => Tensor::from_vec(v[a..b].to_vec(), l.shape(), &Device::Cpu),
        _ => candle_core::bail!("fused operation requires f32, bf16 or f16"),
    }
}

fn cpu_output(x: Tensor) -> Result<(CpuStorage, Shape)> {
    let x = x.contiguous()?;
    let (s, _) = x.storage_and_layout();
    match &*s {
        Storage::Cpu(s) => Ok((s.clone(), x.shape().clone())),
        _ => candle_core::bail!("expected CPU reference output"),
    }
}
#[cfg(all(test, feature = "cuda"))]
mod xent_tests;
