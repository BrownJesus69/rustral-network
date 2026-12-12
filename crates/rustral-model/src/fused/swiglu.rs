use super::{cpu_output, cpu_tensor};
use candle_core::{CpuStorage, CustomOp2, DType, Layout, Result, Shape, Tensor};
pub(super) struct SwiGlu;
impl CustomOp2 for SwiGlu {
    fn name(&self) -> &'static str {
        "rustral-swiglu"
    }
    fn cpu_fwd(
        &self,
        g: &CpuStorage,
        gl: &Layout,
        u: &CpuStorage,
        ul: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        cpu_output(cpu_tensor(g, gl)?.silu()?.mul(&cpu_tensor(u, ul)?)?)
    }
    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        g: &candle_core::CudaStorage,
        gl: &Layout,
        u: &candle_core::CudaStorage,
        ul: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        Ok((
            super::swiglu_cuda::forward(g, gl, u, ul)?,
            gl.shape().clone(),
        ))
    }
    fn bwd(
        &self,
        g: &Tensor,
        u: &Tensor,
        _: &Tensor,
        dy: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        #[cfg(feature = "cuda")]
        if g.device().is_cuda() {
            let (dg, du) = super::swiglu_cuda::backward(g, u, dy)?;
            return Ok((Some(dg), Some(du)));
        }
        let gf = g.to_dtype(DType::F32)?;
        let sigmoid = (gf.neg()?.exp()? + 1.)?.recip()?;
        let derivative = sigmoid.mul(&(gf.mul(&(1. - &sigmoid)?)? + 1.)?)?;
        let dg = dy
            .to_dtype(DType::F32)?
            .mul(&u.to_dtype(DType::F32)?)?
            .mul(&derivative)?
            .to_dtype(g.dtype())?;
        Ok((Some(dg), Some(dy.mul(&g.silu()?)?)))
    }
}
