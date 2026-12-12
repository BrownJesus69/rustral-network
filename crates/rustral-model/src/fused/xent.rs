use super::cpu_tensor;
use candle_core::{CpuStorage, CustomOp2, DType, Layout, Result, Shape, Tensor, D};
pub(super) struct Xent;
fn labels(s: &CpuStorage, l: &Layout) -> Result<Vec<i64>> {
    let (a, b) = l
        .contiguous_offsets()
        .ok_or_else(|| candle_core::Error::Msg("noncontiguous labels".into()))?;
    Ok(s.as_slice::<i64>()?[a..b].to_vec())
}
impl CustomOp2 for Xent {
    fn name(&self) -> &'static str {
        "rustral-cross-entropy"
    }
    fn cpu_fwd(
        &self,
        x: &CpuStorage,
        xl: &Layout,
        y: &CpuStorage,
        yl: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let x = cpu_tensor(x, xl)?.to_dtype(DType::F32)?;
        let (b, t, v) = x.dims3()?;
        let y = labels(y, yl)?;
        let lp = candle_nn::ops::log_softmax(&x, D::Minus1)?.to_vec3::<f32>()?;
        let mut out = Vec::with_capacity(b * (t - 1));
        for bi in 0..b {
            for ti in 0..t - 1 {
                let label = y[bi * t + ti + 1];
                if label == -100 {
                    out.push(0f32)
                } else if label >= 0 && (label as usize) < v {
                    out.push(-lp[bi][ti][label as usize])
                } else {
                    candle_core::bail!("invalid cross-entropy label {label}")
                }
            }
        }
        Ok((CpuStorage::F32(out), Shape::from(b * (t - 1))))
    }
    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        x: &candle_core::CudaStorage,
        xl: &Layout,
        y: &candle_core::CudaStorage,
        yl: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        let (b, t, _) = xl.shape().dims3()?;
        let (out, _) = super::xent_cuda::forward(x, xl, y, yl)?;
        Ok((out, Shape::from(b * (t - 1))))
    }
    fn bwd(
        &self,
        x: &Tensor,
        y: &Tensor,
        _: &Tensor,
        g: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        #[cfg(feature = "cuda")]
        if x.device().is_cuda() {
            return Ok((Some(super::xent_cuda::backward(x, y, g)?), None));
        }
        let (b, t, v) = x.dims3()?;
        let labels = y.to_vec2::<i64>()?;
        let mut onehot = vec![0f32; b * t * v];
        let gr = g.to_vec1::<f32>()?;
        let mut scales = vec![0f32; b * t];
        for bi in 0..b {
            for ti in 0..t - 1 {
                let lab = labels[bi][ti + 1];
                if lab != -100 {
                    if lab < 0 || lab as usize >= v {
                        candle_core::bail!("invalid cross-entropy label {lab}")
                    }
                    onehot[(bi * t + ti) * v + lab as usize] = 1.;
                    scales[bi * t + ti] = gr[bi * (t - 1) + ti];
                }
            }
        }
        let prob = candle_nn::ops::softmax(&x.to_dtype(DType::F32)?, D::Minus1)?;
        let oh = Tensor::from_vec(onehot, (b, t, v), x.device())?;
        let scales = Tensor::from_vec(scales, (b, t, 1), x.device())?;
        let dx = (prob - oh)?.broadcast_mul(&scales)?.to_dtype(x.dtype())?;
        Ok((Some(dx), None))
    }
}
