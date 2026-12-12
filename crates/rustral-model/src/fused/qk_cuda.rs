//! Launches fused head normalization, rotation and BTHD-to-BHTD layout conversion.
use super::{
    cuda::{config, dispatch, function, tensor},
    qk::QkRope,
};
use candle_core::{
    backend::BackendStorage,
    cuda_backend::{
        cudarc::driver::{DeviceRepr, PushKernelArg, ValidAsZeroBits},
        CudaDType, WrapErr,
    },
    CudaStorage, DType, Layout, Result, Shape, Storage, Tensor, WithDType,
};

trait Float: CudaDType + WithDType + DeviceRepr + ValidAsZeroBits {}
impl<T: CudaDType + WithDType + DeviceRepr + ValidAsZeroBits> Float for T {}

pub(super) fn forward(
    x: &CudaStorage,
    xl: &Layout,
    w: &CudaStorage,
    wl: &Layout,
    op: &QkRope,
) -> Result<(CudaStorage, Shape)> {
    let (b, t, h, d) = xl.shape().dims4()?;
    let y = dispatch!(x.dtype(), forward_t, x, xl, w, wl, op)?;
    Ok((y, Shape::from((b, h, t, d))))
}
fn forward_t<T: Float>(
    x: &CudaStorage,
    xl: &Layout,
    w: &CudaStorage,
    wl: &Layout,
    op: &QkRope,
) -> Result<CudaStorage> {
    let dev = x.device();
    let (b, t, h, d) = checked_dims(xl)?;
    let n = xl.shape().elem_count();
    let xs = x
        .as_cuda_slice::<T>()?
        .slice(xl.start_offset()..xl.start_offset() + n);
    let ws = w
        .as_cuda_slice::<f32>()?
        .slice(wl.start_offset()..wl.start_offset() + d as usize);
    let (cs, cl) = op.cos.storage_and_layout();
    let (ss, sl) = op.sin.storage_and_layout();
    let (Storage::Cuda(cs), Storage::Cuda(ss)) = (&*cs, &*ss) else {
        candle_core::bail!("expected CUDA RoPE tables")
    };
    let cv = cs
        .as_cuda_slice::<f32>()?
        .slice(cl.start_offset()..cl.start_offset() + (t * d) as usize);
    let sv = ss
        .as_cuda_slice::<f32>()?
        .slice(sl.start_offset()..sl.start_offset() + (t * d) as usize);
    let y = dev.alloc_zeros::<T>(n)?;
    let f = function(dev, &format!("qknorm_rope_fwd_{}", T::DTYPE.as_str()))?;
    let stream = dev.cuda_stream();
    let mut args = stream.launch_builder(&f);
    let eps = op.eps as f32;
    args.arg(&xs)
        .arg(&ws)
        .arg(&cv)
        .arg(&sv)
        .arg(&y)
        .arg(&b)
        .arg(&t)
        .arg(&h)
        .arg(&d)
        .arg(&eps);
    // SAFETY: checked BTHD input, d-element weights and t*d tables; output has
    // BHTD size with the same element count, written once per logical element.
    unsafe { args.launch(config(b * t * h, 0)) }.w()?;
    Ok(CudaStorage::wrap_cuda_slice(y, dev.clone()))
}
fn checked_dims(l: &Layout) -> Result<(i32, i32, i32, i32)> {
    let (b, t, h, d) = l.shape().dims4()?;
    if !l.is_contiguous() || d == 0 || d % 2 != 0 {
        candle_core::bail!("invalid fused QK layout")
    }
    let cv = |x| i32::try_from(x).map_err(candle_core::Error::wrap);
    cv(b.checked_mul(t)
        .and_then(|v| v.checked_mul(h))
        .ok_or_else(|| candle_core::Error::Msg("QK dimensions overflow".into()))?)?;
    Ok((cv(b)?, cv(t)?, cv(h)?, cv(d)?))
}
pub(super) fn backward(
    x: &Tensor,
    w: &Tensor,
    g: &Tensor,
    op: &QkRope,
) -> Result<(Tensor, Tensor)> {
    let g = g.contiguous()?;
    let (xs, xl) = x.storage_and_layout();
    let (ws, wl) = w.storage_and_layout();
    let (gs, gl) = g.storage_and_layout();
    let (Storage::Cuda(xs), Storage::Cuda(ws), Storage::Cuda(gs)) = (&*xs, &*ws, &*gs) else {
        candle_core::bail!("expected CUDA QK tensors")
    };
    let (dx, dw) = dispatch!(x.dtype(), backward_t, xs, xl, ws, wl, gs, gl, op)?;
    Ok((tensor(dx, x.shape()), tensor(dw, w.shape())))
}
#[allow(clippy::too_many_arguments)]
fn backward_t<T: Float>(
    x: &CudaStorage,
    xl: &Layout,
    w: &CudaStorage,
    wl: &Layout,
    g: &CudaStorage,
    gl: &Layout,
    op: &QkRope,
) -> Result<(CudaStorage, CudaStorage)> {
    let dev = x.device();
    let (b, t, h, d) = checked_dims(xl)?;
    let n = xl.shape().elem_count();
    let xs = x
        .as_cuda_slice::<T>()?
        .slice(xl.start_offset()..xl.start_offset() + n);
    let ws = w
        .as_cuda_slice::<f32>()?
        .slice(wl.start_offset()..wl.start_offset() + d as usize);
    let gs = g
        .as_cuda_slice::<T>()?
        .slice(gl.start_offset()..gl.start_offset() + n);
    let (cs, cl) = op.cos.storage_and_layout();
    let (ss, sl) = op.sin.storage_and_layout();
    let (Storage::Cuda(cs), Storage::Cuda(ss)) = (&*cs, &*ss) else {
        candle_core::bail!("expected CUDA RoPE tables")
    };
    let cv = cs
        .as_cuda_slice::<f32>()?
        .slice(cl.start_offset()..cl.start_offset() + (t * d) as usize);
    let sv = ss
        .as_cuda_slice::<f32>()?
        .slice(sl.start_offset()..sl.start_offset() + (t * d) as usize);
    let dx = dev.alloc_zeros::<T>(n)?;
    let dw = dev.alloc_zeros::<f32>(d as usize)?;
    let f = function(dev, &format!("qknorm_rope_bwd_{}", T::DTYPE.as_str()))?;
    let stream = dev.cuda_stream();
    let mut args = stream.launch_builder(&f);
    let eps = op.eps as f32;
    args.arg(&xs)
        .arg(&ws)
        .arg(&cv)
        .arg(&sv)
        .arg(&gs)
        .arg(&dx)
        .arg(&dw)
        .arg(&b)
        .arg(&t)
        .arg(&h)
        .arg(&d)
        .arg(&eps);
    // SAFETY: all views have checked extents matching B,T,H,D; dx is BTHD,
    // upstream is BHTD, and zeroed dw plus d shared floats support atomic reduction.
    unsafe { args.launch(config(b * t * h, (d as u32) * 4)) }.w()?;
    Ok((
        CudaStorage::wrap_cuda_slice(dx, dev.clone()),
        CudaStorage::wrap_cuda_slice(dw, dev.clone()),
    ))
}
