use super::{cpu_output, cpu_tensor, reference};
use candle_core::{CpuStorage, CustomOp2, Layout, Result, Shape, Tensor};

pub(super) struct QkRope {
    pub eps: f64,
    pub cos: Tensor,
    pub sin: Tensor,
}
impl CustomOp2 for QkRope {
    fn name(&self) -> &'static str {
        "rustral-qknorm-rope"
    }
    fn cpu_fwd(
        &self,
        x: &CpuStorage,
        xl: &Layout,
        w: &CpuStorage,
        wl: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let x = reference(&cpu_tensor(x, xl)?, &cpu_tensor(w, wl)?, self.eps)?;
        let (y, _) = crate::rope::apply_rotary_pos_emb(&x, &x, &self.cos, &self.sin)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        cpu_output(y.transpose(1, 2)?.contiguous()?)
    }
    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        x: &candle_core::CudaStorage,
        xl: &Layout,
        w: &candle_core::CudaStorage,
        wl: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        super::qk_cuda::forward(x, xl, w, wl, self)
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
            let (dx, dw) = super::qk_cuda::backward(x, w, g, self)?;
            return Ok((Some(dx), Some(dw)));
        }
        // Rebuild the reference graph on CPU, seeding it with the upstream gradient.
        let xv = candle_core::Var::from_tensor(&x.detach())?;
        let wv = candle_core::Var::from_tensor(&w.detach())?;
        let n = reference(&xv, &wv, self.eps)?;
        let (y, _) = crate::rope::apply_rotary_pos_emb(&n, &n, &self.cos, &self.sin)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        let grads = y.transpose(1, 2)?.mul(g)?.sum_all()?.backward()?;
        Ok((grads.get(&xv).cloned(), grads.get(&wv).cloned()))
    }
}
