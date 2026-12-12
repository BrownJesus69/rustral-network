//! Elementwise SwiGLU launch boundary.
use super::cuda::{dispatch, function, tensor};
use candle_core::{
    backend::BackendStorage,
    cuda_backend::{
        cudarc::driver::{DeviceRepr, LaunchConfig, PushKernelArg, ValidAsZeroBits},
        CudaDType, WrapErr,
    },
    CudaStorage, DType, Layout, Result, Storage, Tensor, WithDType,
};
trait Float: CudaDType + WithDType + DeviceRepr + ValidAsZeroBits {}
impl<T: CudaDType + WithDType + DeviceRepr + ValidAsZeroBits> Float for T {}

pub(super) fn forward(
    g: &CudaStorage,
    gl: &Layout,
    u: &CudaStorage,
    ul: &Layout,
) -> Result<CudaStorage> {
    dispatch!(g.dtype(), forward_t, g, gl, u, ul)
}
fn forward_t<T: Float>(
    g: &CudaStorage,
    gl: &Layout,
    u: &CudaStorage,
    ul: &Layout,
) -> Result<CudaStorage> {
    let dev = g.device();
    let n = gl.shape().elem_count();
    let gv = g
        .as_cuda_slice::<T>()?
        .slice(gl.start_offset()..gl.start_offset() + n);
    let uv = u
        .as_cuda_slice::<T>()?
        .slice(ul.start_offset()..ul.start_offset() + n);
    let y = dev.alloc_zeros::<T>(n)?;
    let f = function(dev, &format!("swiglu_fwd_{}", T::DTYPE.as_str()))?;
    let stream = dev.cuda_stream();
    let mut a = stream.launch_builder(&f);
    let ni = i64::try_from(n).map_err(candle_core::Error::wrap)?;
    a.arg(&gv).arg(&uv).arg(&y).arg(&ni);
    // SAFETY: contiguous input views have equal n elements and y has n elements.
    unsafe { a.launch(cfg(n)) }.w()?;
    Ok(CudaStorage::wrap_cuda_slice(y, dev.clone()))
}
fn cfg(n: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (n.div_ceil(256).clamp(1, 65535) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}
pub(super) fn backward(g: &Tensor, u: &Tensor, dy: &Tensor) -> Result<(Tensor, Tensor)> {
    let dy = dy.contiguous()?;
    let (gs, gl) = g.storage_and_layout();
    let (us, ul) = u.storage_and_layout();
    let (ds, dl) = dy.storage_and_layout();
    let (Storage::Cuda(gs), Storage::Cuda(us), Storage::Cuda(ds)) = (&*gs, &*us, &*ds) else {
        candle_core::bail!("expected CUDA SwiGLU inputs")
    };
    let (dg, du) = dispatch!(g.dtype(), backward_t, gs, gl, us, ul, ds, dl)?;
    Ok((tensor(dg, g.shape()), tensor(du, u.shape())))
}
fn backward_t<T: Float>(
    g: &CudaStorage,
    gl: &Layout,
    u: &CudaStorage,
    ul: &Layout,
    dy: &CudaStorage,
    dl: &Layout,
) -> Result<(CudaStorage, CudaStorage)> {
    let dev = g.device();
    let n = gl.shape().elem_count();
    let gv = g
        .as_cuda_slice::<T>()?
        .slice(gl.start_offset()..gl.start_offset() + n);
    let uv = u
        .as_cuda_slice::<T>()?
        .slice(ul.start_offset()..ul.start_offset() + n);
    let dv = dy
        .as_cuda_slice::<T>()?
        .slice(dl.start_offset()..dl.start_offset() + n);
    let dg = dev.alloc_zeros::<T>(n)?;
    let du = dev.alloc_zeros::<T>(n)?;
    let f = function(dev, &format!("swiglu_bwd_{}", T::DTYPE.as_str()))?;
    let stream = dev.cuda_stream();
    let mut a = stream.launch_builder(&f);
    let ni = i64::try_from(n).map_err(candle_core::Error::wrap)?;
    a.arg(&gv).arg(&uv).arg(&dv).arg(&dg).arg(&du).arg(&ni);
    // SAFETY: all five arrays cover the same n-element domain; outputs do not alias.
    unsafe { a.launch(cfg(n)) }.w()?;
    Ok((
        CudaStorage::wrap_cuda_slice(dg, dev.clone()),
        CudaStorage::wrap_cuda_slice(du, dev.clone()),
    ))
}
