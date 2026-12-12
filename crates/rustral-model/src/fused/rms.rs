use super::{cpu_output, cpu_tensor, reference};
use candle_core::{CpuStorage, CustomOp2, DType, Layout, Result, Shape, Tensor, D};

pub(super) struct Rms(pub f64);
impl CustomOp2 for Rms {
    fn name(&self) -> &'static str {
        "rustral-rmsnorm"
    }
    fn cpu_fwd(
        &self,
        x: &CpuStorage,
        xl: &Layout,
        w: &CpuStorage,
        wl: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        cpu_output(reference(&cpu_tensor(x, xl)?, &cpu_tensor(w, wl)?, self.0)?)
    }
    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        x: &candle_core::CudaStorage,
        xl: &Layout,
        w: &candle_core::CudaStorage,
        wl: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        Ok((
            super::cuda::rms_fwd(x, xl, w, wl, self.0 as f32)?,
            xl.shape().clone(),
        ))
    }
    fn bwd(
        &self,
        x: &Tensor,
        w: &Tensor,
        _: &Tensor,
        g: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        #[cfg(feature = "cuda")]
        if x.device().is_cuda() {
            let (dx, dw) = super::cuda::rms_bwd(x, w, g, self.0 as f32)?;
            return Ok((Some(dx), Some(dw)));
        }
        let xf = x.to_dtype(DType::F32)?;
        let gf = g.to_dtype(DType::F32)?;
        let r = (xf.sqr()?.mean_keepdim(D::Minus1)? + self.0)?
            .sqrt()?
            .recip()?;
        let gw = gf.broadcast_mul(w)?;
        let dot = gw.mul(&xf)?.mean_keepdim(D::Minus1)?;
        let dx = (gw.broadcast_mul(&r)? - xf.broadcast_mul(&(dot * r.sqr()?.mul(&r)?)?)?)?
            .to_dtype(x.dtype())?;
        let rows = x.elem_count() / w.elem_count();
        let dw = gf
            .mul(&xf)?
            .broadcast_mul(&r)?
            .reshape((rows, w.elem_count()))?
            .sum(0)?;
        Ok((Some(dx), Some(dw)))
    }
}
