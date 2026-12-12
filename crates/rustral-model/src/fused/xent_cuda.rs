//! Row-wise causal cross-entropy. Only row losses/LSE are materialized in f32.
use super::cuda::{config, dispatch, function, tensor};
use candle_core::{
    backend::BackendStorage,
    cuda_backend::{
        cudarc::driver::{DeviceRepr, PushKernelArg, ValidAsZeroBits},
        CudaDType, WrapErr,
    },
    CudaStorage, DType, Layout, Result, Storage, Tensor, WithDType,
};
trait Float: CudaDType + WithDType + DeviceRepr + ValidAsZeroBits {}
impl<T: CudaDType + WithDType + DeviceRepr + ValidAsZeroBits> Float for T {}
fn dims(l: &Layout) -> Result<(i32, i32, i32)> {
    let (b, t, v) = l.shape().dims3()?;
    if t < 2 || v == 0 || !l.is_contiguous() {
        candle_core::bail!("invalid cross-entropy layout")
    }
    let cv = |x| i32::try_from(x).map_err(candle_core::Error::wrap);
    cv(b.checked_mul(t)
        .ok_or_else(|| candle_core::Error::Msg("cross-entropy dimensions overflow".into()))?)?;
    Ok((cv(b)?, cv(t)?, cv(v)?))
}
pub(super) fn forward(
    x: &CudaStorage,
    xl: &Layout,
    y: &CudaStorage,
    yl: &Layout,
) -> Result<(CudaStorage, CudaStorage)> {
    dispatch!(x.dtype(), forward_t, x, xl, y, yl)
}
fn forward_t<T: Float>(
    x: &CudaStorage,
    xl: &Layout,
    y: &CudaStorage,
    yl: &Layout,
) -> Result<(CudaStorage, CudaStorage)> {
    let dev = x.device();
    let (b, t, v) = dims(xl)?;
    let n = xl.shape().elem_count();
    let xv = x
        .as_cuda_slice::<T>()?
        .slice(xl.start_offset()..xl.start_offset() + n);
    let yv = y
        .as_cuda_slice::<i64>()?
        .slice(yl.start_offset()..yl.start_offset() + (b * t) as usize);
    let rows = b * (t - 1);
    let loss = dev.alloc_zeros::<f32>(rows as usize)?;
    let lse = dev.alloc_zeros::<f32>(rows as usize)?;
    let f = function(dev, &format!("xent_fwd_{}", T::DTYPE.as_str()))?;
    let stream = dev.cuda_stream();
    let mut a = stream.launch_builder(&f);
    a.arg(&xv)
        .arg(&yv)
        .arg(&loss)
        .arg(&lse)
        .arg(&b)
        .arg(&t)
        .arg(&v);
    // SAFETY: caller validates shifted labels before dispatch; contiguous logits
    // cover B*T*V, labels B*T, and both outputs B*(T-1) floats.
    unsafe { a.launch(config(rows, 0)) }.w()?;
    Ok((
        CudaStorage::wrap_cuda_slice(loss, dev.clone()),
        CudaStorage::wrap_cuda_slice(lse, dev.clone()),
    ))
}
pub(super) fn backward(x: &Tensor, y: &Tensor, g: &Tensor) -> Result<Tensor> {
    let g = g.contiguous()?;
    let (xs, xl) = x.storage_and_layout();
    let (ys, yl) = y.storage_and_layout();
    let (gs, gl) = g.storage_and_layout();
    let (Storage::Cuda(xs), Storage::Cuda(ys), Storage::Cuda(gs)) = (&*xs, &*ys, &*gs) else {
        candle_core::bail!("expected CUDA cross-entropy tensors")
    };
    let (_, lse) = forward(xs, xl, ys, yl)?;
    let dx = dispatch!(x.dtype(), backward_t, xs, xl, ys, yl, gs, gl, &lse)?;
    Ok(tensor(dx, x.shape()))
}
fn backward_t<T: Float>(
    x: &CudaStorage,
    xl: &Layout,
    y: &CudaStorage,
    yl: &Layout,
    g: &CudaStorage,
    gl: &Layout,
    lse: &CudaStorage,
) -> Result<CudaStorage> {
    let dev = x.device();
    let (b, t, v) = dims(xl)?;
    let n = xl.shape().elem_count();
    let xv = x
        .as_cuda_slice::<T>()?
        .slice(xl.start_offset()..xl.start_offset() + n);
    let yv = y
        .as_cuda_slice::<i64>()?
        .slice(yl.start_offset()..yl.start_offset() + (b * t) as usize);
    let gv = g
        .as_cuda_slice::<f32>()?
        .slice(gl.start_offset()..gl.start_offset() + (b * (t - 1)) as usize);
    let lv = lse.as_cuda_slice::<f32>()?;
    let dx = dev.alloc_zeros::<T>(n)?;
    let f = function(dev, &format!("xent_bwd_{}", T::DTYPE.as_str()))?;
    let stream = dev.cuda_stream();
    let mut a = stream.launch_builder(&f);
    a.arg(&xv)
        .arg(&yv)
        .arg(lv)
        .arg(&gv)
        .arg(&dx)
        .arg(&b)
        .arg(&t)
        .arg(&v);
    // SAFETY: same validated labels and extents as forward; dx has B*T*V elements,
    // including zero writes for ignored labels and the unshifted final position.
    unsafe { a.launch(config(b * t, 0)) }.w()?;
    Ok(CudaStorage::wrap_cuda_slice(dx, dev.clone()))
}
