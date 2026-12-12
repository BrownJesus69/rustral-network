//! Memory-lean query-chunked scaled dot-product attention with FlashAttention-style recomputation
//! backward via `candle_core::CustomOp3`.
//!
//! Instead of materializing `[B, n_heads, T, T]` score, mask, and softmax tensors and retaining
//! them across all transformer layers for autograd backward, this module processes queries in
//! blocks of `chunk_size`, truncating keys to the causal upper bound `k_end = past_len + q_end`
//! and recomputing per-block softmax probabilities on the fly during backward.

use std::sync::Mutex;

use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, CustomOp3, DType, Layout, Shape, Storage, Tensor, D};
use candle_nn::ops::{softmax, softmax_last_dim};

use crate::error::{ModelError, Result};
use crate::mask::cached_causal_mask;

fn row_softmax(scores: &Tensor) -> candle_core::Result<Tensor> {
    let (bsz, n_heads, seq_len, _) = scores.dims4()?;
    let n_rows = bsz * n_heads * seq_len;
    if !scores.device().is_cpu() || n_rows >= 64 {
        softmax_last_dim(&scores.contiguous()?)
    } else {
        softmax(scores, D::Minus1)
    }
}

/// Computes query-chunked causal GQA attention on detached tensors without building an autograd
/// graph, freeing each block's `[B, n_heads, chunk, k_end]` temporaries immediately.
#[allow(clippy::too_many_arguments)]
fn chunked_sdpa_fwd_detached(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    chunk_size: usize,
    past_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pad_bias: Option<&Tensor>,
) -> candle_core::Result<Tensor> {
    let (bsz, _, seq_len, _) = q.dims4()?;
    let total_len = k.dim(2)?;
    let dtype = q.dtype();
    let device = q.device();
    let n_rep = n_heads / n_kv_heads;
    let scale = (head_dim as f64).sqrt();

    let mut o_chunks = Vec::with_capacity(seq_len.div_ceil(chunk_size));
    let mut q_start = 0usize;
    while q_start < seq_len {
        let c = (seq_len - q_start).min(chunk_size);
        let k_end = (past_len + q_start + c).min(total_len);

        let q_blk = q.narrow(2, q_start, c)?.contiguous()?;
        let k_blk = if k_end < total_len {
            k.narrow(2, 0, k_end)?.contiguous()?
        } else {
            k.clone()
        };
        let v_blk = if k_end < total_len {
            v.narrow(2, 0, k_end)?.contiguous()?
        } else {
            v.clone()
        };

        let q_gqa = q_blk.reshape((bsz, n_kv_heads, n_rep * c, head_dim))?;
        let raw_scores = q_gqa
            .matmul(&k_blk.transpose(2, 3)?)?
            .reshape((bsz, n_heads, c, k_end))?;

        let mut scores = (raw_scores.to_dtype(DType::F32)? / scale)?;
        if c > 1 || k_end > past_len + q_start + 1 {
            let causal = cached_causal_mask(c, k_end, past_len + q_start, device)
                .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
            scores = scores.broadcast_add(&causal)?;
        }
        if let Some(pb) = pad_bias {
            let pb_blk = pb.narrow(3, 0, k_end)?;
            scores = scores.broadcast_add(&pb_blk)?;
        }

        let probs = row_softmax(&scores)?.to_dtype(dtype)?;
        let probs_gqa = probs.reshape((bsz, n_kv_heads, n_rep * c, k_end))?;
        let o_blk = probs_gqa
            .matmul(&v_blk)?
            .reshape((bsz, n_heads, c, head_dim))?;
        o_chunks.push(o_blk);
        q_start += c;
    }

    if o_chunks.len() == 1 {
        Ok(o_chunks.remove(0))
    } else {
        Tensor::cat(&o_chunks, 2)
    }
}

struct ChunkedAttnOp {
    precomputed: Mutex<Option<Tensor>>,
    chunk_size: usize,
    past_len: usize,
    n_kv_heads: usize,
    pad_bias: Option<Tensor>,
}

impl ChunkedAttnOp {
    fn take_precomputed(&self) -> candle_core::Result<Tensor> {
        let mut guard = self
            .precomputed
            .lock()
            .map_err(|_| candle_core::Error::Msg("ChunkedAttnOp mutex poisoned".to_string()))?;
        guard.take().ok_or_else(|| {
            candle_core::Error::Msg("ChunkedAttnOp forward output already consumed".to_string())
        })
    }
}

impl CustomOp3 for ChunkedAttnOp {
    fn name(&self) -> &'static str {
        "chunked-sdpa"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        let out = self.take_precomputed()?;
        let (storage, layout) = out.storage_and_layout();
        match &*storage {
            Storage::Cpu(s) => Ok((s.try_clone(layout)?, out.shape().clone())),
            _ => candle_core::bail!("ChunkedAttnOp expected CpuStorage"),
        }
    }

    fn cuda_fwd(
        &self,
        _s1: &candle_core::CudaStorage,
        _l1: &Layout,
        _s2: &candle_core::CudaStorage,
        _l2: &Layout,
        _s3: &candle_core::CudaStorage,
        _l3: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        let out = self.take_precomputed()?;
        let (storage, layout) = out.storage_and_layout();
        match &*storage {
            Storage::Cuda(s) => Ok((s.try_clone(layout)?, out.shape().clone())),
            _ => candle_core::bail!("ChunkedAttnOp expected CudaStorage"),
        }
    }

    fn metal_fwd(
        &self,
        _s1: &candle_core::MetalStorage,
        _l1: &Layout,
        _s2: &candle_core::MetalStorage,
        _l2: &Layout,
        _s3: &candle_core::MetalStorage,
        _l3: &Layout,
    ) -> candle_core::Result<(candle_core::MetalStorage, Shape)> {
        let out = self.take_precomputed()?;
        let (storage, layout) = out.storage_and_layout();
        match &*storage {
            Storage::Metal(s) => Ok((s.try_clone(layout)?, out.shape().clone())),
            _ => candle_core::bail!("ChunkedAttnOp expected MetalStorage"),
        }
    }

    fn bwd(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        _res: &Tensor,
        grad_res: &Tensor,
    ) -> candle_core::Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
        let q = q.detach().contiguous()?;
        let k = k.detach().contiguous()?;
        let v = v.detach().contiguous()?;
        let grad_out = grad_res.detach().contiguous()?;

        let (bsz, n_heads, seq_len, head_dim) = q.dims4()?;
        let total_len = k.dim(2)?;
        let dtype = q.dtype();
        let device = q.device();
        let n_kv_heads = self.n_kv_heads;
        let n_rep = n_heads / n_kv_heads;
        let scale = (head_dim as f64).sqrt();

        let dk_acc = Tensor::zeros((bsz, n_kv_heads, total_len, head_dim), DType::F32, device)?;
        let dv_acc = Tensor::zeros((bsz, n_kv_heads, total_len, head_dim), DType::F32, device)?;
        let mut dq_chunks = Vec::with_capacity(seq_len.div_ceil(self.chunk_size));

        let mut q_start = 0usize;
        while q_start < seq_len {
            let c = (seq_len - q_start).min(self.chunk_size);
            let k_end = (self.past_len + q_start + c).min(total_len);

            let q_blk = q.narrow(2, q_start, c)?.contiguous()?;
            let do_blk = grad_out.narrow(2, q_start, c)?.contiguous()?;
            let k_blk = if k_end < total_len {
                k.narrow(2, 0, k_end)?.contiguous()?
            } else {
                k.clone()
            };
            let v_blk = if k_end < total_len {
                v.narrow(2, 0, k_end)?.contiguous()?
            } else {
                v.clone()
            };

            let q_gqa = q_blk.reshape((bsz, n_kv_heads, n_rep * c, head_dim))?;
            let do_gqa = do_blk.reshape((bsz, n_kv_heads, n_rep * c, head_dim))?;

            // Recompute softmax probabilities P for this query block.
            let raw_scores = q_gqa
                .matmul(&k_blk.transpose(2, 3)?)?
                .reshape((bsz, n_heads, c, k_end))?;
            let mut scores = (raw_scores.to_dtype(DType::F32)? / scale)?;
            if c > 1 || k_end > self.past_len + q_start + 1 {
                let causal = cached_causal_mask(c, k_end, self.past_len + q_start, device)
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                scores = scores.broadcast_add(&causal)?;
            }
            if let Some(ref pb) = self.pad_bias {
                let pb_blk = pb.narrow(3, 0, k_end)?;
                scores = scores.broadcast_add(&pb_blk)?;
            }

            let p_f32 = row_softmax(&scores)?;
            let p_dt = p_f32.to_dtype(dtype)?;
            let p_gqa = p_dt.reshape((bsz, n_kv_heads, n_rep * c, k_end))?;

            // dV += P^T @ dO (summed across GQA repeat heads in one batched GEMM).
            let dv_blk = p_gqa
                .transpose(2, 3)?
                .matmul(&do_gqa)?
                .to_dtype(DType::F32)?;
            let dv_sum = (dv_acc.narrow(2, 0, k_end)? + dv_blk)?;
            dv_acc.slice_set(&dv_sum, 2, 0)?;

            // dP = dO @ V^T, dS = P * (dP - sum_j(P * dP)) / sqrt(head_dim).
            let dp_f32 = do_gqa
                .matmul(&v_blk.transpose(2, 3)?)?
                .reshape((bsz, n_heads, c, k_end))?
                .to_dtype(DType::F32)?;
            let row_dot = (&p_f32 * &dp_f32)?.sum_keepdim(D::Minus1)?;
            let ds_f32 = ((&p_f32 * dp_f32.broadcast_sub(&row_dot)?)? / scale)?;
            let ds_dt = ds_f32.to_dtype(dtype)?;
            let ds_gqa = ds_dt.reshape((bsz, n_kv_heads, n_rep * c, k_end))?;

            // dQ_blk = dS @ K.
            let dq_blk = ds_gqa
                .matmul(&k_blk)?
                .reshape((bsz, n_heads, c, head_dim))?;
            dq_chunks.push(dq_blk);

            // dK += dS^T @ Q (summed across GQA repeat heads in one batched GEMM).
            let dk_blk = ds_gqa
                .transpose(2, 3)?
                .matmul(&q_gqa)?
                .to_dtype(DType::F32)?;
            let dk_sum = (dk_acc.narrow(2, 0, k_end)? + dk_blk)?;
            dk_acc.slice_set(&dk_sum, 2, 0)?;

            q_start += c;
        }

        let dq = if dq_chunks.len() == 1 {
            dq_chunks.remove(0)
        } else {
            Tensor::cat(&dq_chunks, 2)?
        };
        let dk = dk_acc.to_dtype(dtype)?;
        let dv = dv_acc.to_dtype(dtype)?;
        Ok((Some(dq), Some(dk), Some(dv)))
    }
}

/// Runs memory-lean query-chunked causal GQA scaled dot-product attention.
///
/// - `q`: `[B, n_heads, T_q, head_dim]`
/// - `k`, `v`: `[B, n_kv_heads, T_k, head_dim]` where `T_k == past_len + T_q`
/// - `attention_mask`: optional `[B, T_k]` 1/0 mask (1 = attend, 0 = mask with `-1e9`)
#[allow(clippy::too_many_arguments)]
pub(crate) fn chunked_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    chunk_size: usize,
    past_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    attention_mask: Option<&Tensor>,
) -> Result<Tensor> {
    let (bsz, _, _seq_len, _) = q.dims4()?;
    let total_len = k.dim(2)?;
    let pad_bias = match attention_mask {
        Some(mask) => {
            let (mask_b, mask_t) = mask.dims2()?;
            if mask_b != bsz || mask_t != total_len {
                return Err(ModelError::InvalidShape {
                    expected: format!("[{bsz}, {total_len}]"),
                    actual: format!("[{mask_b}, {mask_t}]"),
                });
            }
            let mask_f32 = mask.detach().to_dtype(DType::F32)?;
            Some(
                (((mask_f32.neg()? + 1.0)? * -1e9_f64)?)
                    .unsqueeze(1)?
                    .unsqueeze(2)?
                    .contiguous()?,
            )
        }
        None => None,
    };

    let q_c = q.contiguous()?;
    let k_c = k.contiguous()?;
    let v_c = v.contiguous()?;

    let out_det = chunked_sdpa_fwd_detached(
        &q_c.detach(),
        &k_c.detach(),
        &v_c.detach(),
        chunk_size,
        past_len,
        n_heads,
        n_kv_heads,
        head_dim,
        pad_bias.as_ref(),
    )?;

    if !q_c.track_op() && !k_c.track_op() && !v_c.track_op() {
        return Ok(out_det);
    }

    let op = ChunkedAttnOp {
        precomputed: Mutex::new(Some(out_det)),
        chunk_size,
        past_len,
        n_kv_heads,
        pad_bias,
    };
    Ok(q_c.apply_op3(&k_c, &v_c, op)?)
}
