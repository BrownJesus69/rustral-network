//! Minimal checked CUDA launch boundary. No kernels are loaded in CPU-only builds.
use candle_core::{
    backend::BackendStorage,
    cuda_backend::{
        cudarc::{
            driver::{LaunchConfig, PushKernelArg},
            nvrtc::compile_ptx,
        },
        CudaDType, WrapErr,
    },
    CudaStorage, DType, Layout, Result, Storage, Tensor,
};
use std::sync::OnceLock;

pub(super) fn function(
    dev: &candle_core::CudaDevice,
    name: &str,
) -> Result<candle_core::cuda_backend::cudarc::driver::CudaFunction> {
    static PTX: OnceLock<std::result::Result<String, String>> = OnceLock::new();
    let ptx = PTX.get_or_init(|| {
        compile_ptx(include_str!("kernels.cu"))
            .map(|p| p.to_src())
            .map_err(|e| format!("NVRTC: {e}"))
    });
    let ptx = ptx
        .as_ref()
        .map_err(|e| candle_core::Error::Msg(e.clone()))?;
    Ok(dev
        .get_or_load_custom_func(name, "rustral-fused-v1", ptx)?
        .into_cuda_function())
}

fn dims(l: &Layout) -> Result<(i32, i32)> {
    if !l.is_contiguous() {
        candle_core::bail!("fused input must be contiguous")
    }
    let d = *l
        .dims()
        .last()
        .ok_or_else(|| candle_core::Error::Msg("fused scalar input".into()))?;
    let rows = l.shape().elem_count() / d;
    Ok((
        i32::try_from(rows).map_err(candle_core::Error::wrap)?,
        i32::try_from(d).map_err(candle_core::Error::wrap)?,
    ))
}
pub(super) fn config(rows: i32, shared: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (((rows as u32).div_ceil(4)).clamp(1, 128), 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: shared,
    }
}
macro_rules! dispatch {
    ($dtype:expr, $f:ident, $($arg:expr),*) => {
        match $dtype {
            DType::F32 => $f::<f32>($($arg),*),
            DType::BF16 => $f::<half::bf16>($($arg),*),
            DType::F16 => $f::<half::f16>($($arg),*),
            d => candle_core::bail!("unsupported fused dtype {d:?}"),
        }
    };
}

pub(super) fn rms_fwd(
    x: &CudaStorage,
    xl: &Layout,
    w: &CudaStorage,
    wl: &Layout,
    eps: f32,
) -> Result<CudaStorage> {
    dispatch!(x.dtype(), rms_fwd_t, x, xl, w, wl, eps)
}
fn rms_fwd_t<
    T: CudaDType
        + candle_core::WithDType
        + candle_core::cuda_backend::cudarc::driver::DeviceRepr
        + candle_core::cuda_backend::cudarc::driver::ValidAsZeroBits,
>(
    x: &CudaStorage,
    xl: &Layout,
    w: &CudaStorage,
    wl: &Layout,
    eps: f32,
) -> Result<CudaStorage> {
    let dev = x.device();
    let (rows, d) = dims(xl)?;
    let xs = x
        .as_cuda_slice::<T>()?
        .slice(xl.start_offset()..xl.start_offset() + xl.shape().elem_count());
    let ws = w
        .as_cuda_slice::<f32>()?
        .slice(wl.start_offset()..wl.start_offset() + d as usize);
    let y = dev.alloc_zeros::<T>(xl.shape().elem_count())?;
    let f = function(dev, &format!("rmsnorm_fwd_{}", T::DTYPE.as_str()))?;
    let stream = dev.cuda_stream();
    let mut b = stream.launch_builder(&f);
    b.arg(&xs).arg(&ws).arg(&y).arg(&rows).arg(&d).arg(&eps);
    // SAFETY: contiguous views are bounds-checked above; output has rows*d elements,
    // weights have d f32 elements, and the kernel writes each output element once.
    unsafe { b.launch(config(rows, 0)) }.w()?;
    Ok(CudaStorage::wrap_cuda_slice(y, dev.clone()))
}
pub(super) fn rms_bwd(x: &Tensor, w: &Tensor, g: &Tensor, eps: f32) -> Result<(Tensor, Tensor)> {
    let g = g.contiguous()?;
    let (xs, xl) = x.storage_and_layout();
    let (ws, wl) = w.storage_and_layout();
    let (gs, gl) = g.storage_and_layout();
    let (Storage::Cuda(xs), Storage::Cuda(ws), Storage::Cuda(gs)) = (&*xs, &*ws, &*gs) else {
        candle_core::bail!("expected CUDA RMSNorm inputs")
    };
    let (dx, dw) = dispatch!(x.dtype(), rms_bwd_t, xs, xl, ws, wl, gs, gl, eps)?;
    Ok((tensor(dx, x.shape()), tensor(dw, w.shape())))
}
pub(super) fn tensor(s: CudaStorage, shape: &candle_core::Shape) -> Tensor {
    Tensor::from_storage(
        Storage::Cuda(s),
        shape.clone(),
        candle_core::op::BackpropOp::none(),
        false,
    )
}
fn rms_bwd_t<
    T: CudaDType
        + candle_core::WithDType
        + candle_core::cuda_backend::cudarc::driver::DeviceRepr
        + candle_core::cuda_backend::cudarc::driver::ValidAsZeroBits,
>(
    x: &CudaStorage,
    xl: &Layout,
    w: &CudaStorage,
    wl: &Layout,
    g: &CudaStorage,
    gl: &Layout,
    eps: f32,
) -> Result<(CudaStorage, CudaStorage)> {
    let dev = x.device();
    let (rows, d) = dims(xl)?;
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
    let dx = dev.alloc_zeros::<T>(n)?;
    let dw = dev.alloc_zeros::<f32>(d as usize)?;
    let f = function(dev, &format!("rmsnorm_bwd_{}", T::DTYPE.as_str()))?;
    let stream = dev.cuda_stream();
    let mut b = stream.launch_builder(&f);
    b.arg(&xs)
        .arg(&ws)
        .arg(&gs)
        .arg(&dx)
        .arg(&dw)
        .arg(&rows)
        .arg(&d)
        .arg(&eps);
    // SAFETY: inputs and outputs cover rows*d elements; weights/gradient cover d;
    // dw is zero-initialized for atomics and shared memory reserves d floats.
    unsafe { b.launch(config(rows, (d as u32) * 4)) }.w()?;
    Ok((
        CudaStorage::wrap_cuda_slice(dx, dev.clone()),
        CudaStorage::wrap_cuda_slice(dw, dev.clone()),
    ))
}

pub(super) use dispatch;
