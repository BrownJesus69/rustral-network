//! Grouped-Query Attention (GQA) with QK RMSNorm, RoPE, and KV caching.

use candle_core::{Module, Tensor, D};
use candle_nn::{Linear, VarBuilder};

use crate::config::RustralConfig;
use crate::error::Result;
use crate::lora::LoraLinear;
use crate::norm::RmsNorm;
use crate::rope::{apply_rope_fused_bhtd, apply_rotary_pos_emb, RopeSlice};

pub use crate::kv_cache::KvCache;

/// Repeats key/value heads `n_rep` times along the head dimension using `expand` + `reshape`.
/// Input shape: `[B, T, n_kv_heads, head_dim]`.
/// Output shape: `[B, T, n_kv_heads * n_rep, head_dim]`.
pub fn repeat_kv(x: &Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x.clone());
    }
    let (bsz, seq_len, n_kv_heads, head_dim) = x.dims4()?;
    let expanded = x
        .unsqueeze(3)?
        .expand((bsz, seq_len, n_kv_heads, n_rep, head_dim))?;
    Ok(expanded.reshape((bsz, seq_len, n_kv_heads * n_rep, head_dim))?)
}

/// Grouped-query self-attention layer with per-head QK RMSNorm applied before RoPE.
#[derive(Debug, Clone)]
pub struct Attention {
    pub(crate) q_proj: LoraLinear,
    pub(crate) k_proj: LoraLinear,
    pub(crate) v_proj: LoraLinear,
    pub(crate) o_proj: LoraLinear,
    pub(crate) qkv_fused: Option<Linear>,
    pub(crate) q_norm: RmsNorm,
    pub(crate) k_norm: RmsNorm,
    pub(crate) n_heads: usize,
    pub(crate) n_kv_heads: usize,
    pub(crate) n_rep: usize,
    pub(crate) head_dim: usize,
    pub(crate) attn_chunk_size: usize,
}

impl Attention {
    /// Loads attention weights from `vb` (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `q_norm`, `k_norm`).
    pub fn load(config: &RustralConfig, vb: VarBuilder) -> Result<Self> {
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_key_value_heads;
        let head_dim = config.head_dim;
        let n_rep = n_heads / n_kv_heads;

        let q_proj =
            LoraLinear::load_no_bias(config.hidden_size, n_heads * head_dim, vb.pp("q_proj"))?;
        let k_proj =
            LoraLinear::load_no_bias(config.hidden_size, n_kv_heads * head_dim, vb.pp("k_proj"))?;
        let v_proj =
            LoraLinear::load_no_bias(config.hidden_size, n_kv_heads * head_dim, vb.pp("v_proj"))?;
        let o_proj =
            LoraLinear::load_no_bias(n_heads * head_dim, config.hidden_size, vb.pp("o_proj"))?;
        let qkv_fused = if !q_proj.base().weight().is_variable()
            && !k_proj.base().weight().is_variable()
            && !v_proj.base().weight().is_variable()
        {
            let fused_w = Tensor::cat(
                &[
                    q_proj.base().weight(),
                    k_proj.base().weight(),
                    v_proj.base().weight(),
                ],
                0,
            )?;
            Some(Linear::new(fused_w, None))
        } else {
            None
        };
        let q_norm = RmsNorm::load(head_dim, config.rms_norm_eps, vb.pp("q_norm"))?;
        let k_norm = RmsNorm::load(head_dim, config.rms_norm_eps, vb.pp("k_norm"))?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            qkv_fused,
            q_norm,
            k_norm,
            n_heads,
            n_kv_heads,
            n_rep,
            head_dim,
            attn_chunk_size: 0,
        })
    }

    /// Configures query-chunked attention block size (`0` disables chunking).
    pub fn set_attn_chunk_size(&mut self, chunk_size: usize) {
        self.attn_chunk_size = chunk_size;
    }

    /// Returns the active query-chunked attention block size (`0` = disabled).
    pub fn attn_chunk_size(&self) -> usize {
        self.attn_chunk_size
    }

    pub(crate) fn visit_linears(
        &self,
        prefix: &str,
        f: &mut impl FnMut(String, &LoraLinear) -> Result<()>,
    ) -> Result<()> {
        f(format!("{prefix}.q_proj"), &self.q_proj)?;
        f(format!("{prefix}.k_proj"), &self.k_proj)?;
        f(format!("{prefix}.v_proj"), &self.v_proj)?;
        f(format!("{prefix}.o_proj"), &self.o_proj)?;
        Ok(())
    }

    pub(crate) fn visit_linears_mut(
        &mut self,
        prefix: &str,
        f: &mut impl FnMut(String, &mut LoraLinear) -> Result<()>,
    ) -> Result<()> {
        f(format!("{prefix}.q_proj"), &mut self.q_proj)?;
        f(format!("{prefix}.k_proj"), &mut self.k_proj)?;
        f(format!("{prefix}.v_proj"), &mut self.v_proj)?;
        f(format!("{prefix}.o_proj"), &mut self.o_proj)?;
        Ok(())
    }

    /// Runs causal grouped-query self-attention, optionally updating `layer_cache`.
    ///
    /// - `x`: `[B, T_new, hidden_size]`
    /// - `cos`, `sin`: `[T_new, head_dim]`
    /// - `attention_mask`: optional `[B, T_total]` 1/0 mask (1 = attend, 0 = mask with `-1e9`)
    pub fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        layer_cache: Option<&mut Option<(Tensor, Tensor)>>,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let rope = RopeSlice {
            cos,
            sin,
            cos_half: None,
            sin_half: None,
        };
        let target = match layer_cache {
            Some(slot) => CacheTarget::Slot(slot),
            None => CacheTarget::None,
        };
        self.forward_impl(x, rope, target, attention_mask)
    }

    pub(crate) fn forward_cached(
        &self,
        x: &Tensor,
        rope: RopeSlice<'_>,
        kv_cache: Option<(&mut KvCache, usize)>,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let target = match kv_cache {
            Some((cache, layer_idx)) => CacheTarget::Preallocated(cache, layer_idx),
            None => CacheTarget::None,
        };
        self.forward_impl(x, rope, target, attention_mask)
    }

    fn forward_impl(
        &self,
        x: &Tensor,
        rope: RopeSlice<'_>,
        cache: CacheTarget<'_>,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (bsz, seq_len, _) = x.dims3()?;

        let (xq, xk, xv) = self.project_qkv(x, bsz, seq_len)?;

        let (xq_bhtd, xk_bhtd) = self.norm_rope(xq, xk, rope, bsz, seq_len)?;
        let xv_bhtd = if seq_len == 1 {
            xv.contiguous()?
                .reshape((bsz, self.n_kv_heads, 1, self.head_dim))?
        } else {
            xv.transpose(1, 2)?.contiguous()?
        };

        let (xk_bhtd, xv_bhtd, past_len) = match cache {
            CacheTarget::Preallocated(kv, layer_idx) => {
                kv.append_layer_bhtd(layer_idx, &xk_bhtd, &xv_bhtd)?
            }
            CacheTarget::Slot(slot) => KvCache::append_slot(slot, &xk_bhtd, &xv_bhtd)?,
            CacheTarget::None => (xk_bhtd, xv_bhtd, 0),
        };

        let output = self.compute_sdpa(&xq_bhtd, &xk_bhtd, &xv_bhtd, past_len, attention_mask)?;
        let output = if seq_len == 1 {
            output.reshape((bsz, 1, self.n_heads * self.head_dim))?
        } else {
            output.transpose(1, 2)?.contiguous()?.reshape((
                bsz,
                seq_len,
                self.n_heads * self.head_dim,
            ))?
        };

        self.o_proj.forward(&output)
    }

    pub(crate) fn compute_sdpa(
        &self,
        xq_bhtd: &Tensor,
        xk_bhtd: &Tensor,
        xv_bhtd: &Tensor,
        past_len: usize,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let seq_len = xq_bhtd.dim(2)?;
        if self.attn_chunk_size > 0 && seq_len > 1 {
            crate::chunked_attn::chunked_sdpa(
                xq_bhtd,
                xk_bhtd,
                xv_bhtd,
                self.attn_chunk_size,
                past_len,
                self.n_heads,
                self.n_kv_heads,
                self.head_dim,
                attention_mask,
            )
        } else {
            self.compute_sdpa_eager(xq_bhtd, xk_bhtd, xv_bhtd, past_len, attention_mask)
        }
    }

    pub(crate) fn project_qkv(
        &self,
        x: &Tensor,
        bsz: usize,
        seq_len: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let q_shape = (bsz, seq_len, self.n_heads, self.head_dim);
        let kv_shape = (bsz, seq_len, self.n_kv_heads, self.head_dim);
        if bsz * seq_len == 1
            && self.q_proj.lora().is_none()
            && self.k_proj.lora().is_none()
            && self.v_proj.lora().is_none()
        {
            if let Some(qkv) = &self.qkv_fused {
                let q_dim = self.n_heads * self.head_dim;
                let kv_dim = self.n_kv_heads * self.head_dim;
                let proj = qkv.forward(x)?;
                return Ok((
                    proj.narrow(D::Minus1, 0, q_dim)?.reshape(q_shape)?,
                    proj.narrow(D::Minus1, q_dim, kv_dim)?.reshape(kv_shape)?,
                    proj.narrow(D::Minus1, q_dim + kv_dim, kv_dim)?
                        .reshape(kv_shape)?,
                ));
            }
        }
        Ok((
            self.q_proj.forward(x)?.reshape(q_shape)?,
            self.k_proj.forward(x)?.reshape(kv_shape)?,
            self.v_proj.forward(x)?.reshape(kv_shape)?,
        ))
    }

    pub(crate) fn norm_rope(
        &self,
        xq: Tensor,
        xk: Tensor,
        rope: RopeSlice<'_>,
        bsz: usize,
        seq_len: usize,
    ) -> Result<(Tensor, Tensor)> {
        if crate::fused::enabled(&xq)
            && rope.cos.rank() == 2
            && rope.sin.rank() == 2
            && !rope.cos.track_op()
            && !rope.sin.track_op()
        {
            return Ok((
                crate::fused::qk_rope(
                    &xq,
                    self.q_norm.weight(),
                    self.q_norm.eps(),
                    rope.cos,
                    rope.sin,
                )?,
                crate::fused::qk_rope(
                    &xk,
                    self.k_norm.weight(),
                    self.k_norm.eps(),
                    rope.cos,
                    rope.sin,
                )?,
            ));
        }
        self.apply_rope(
            self.q_norm.forward(&xq)?,
            self.k_norm.forward(&xk)?,
            rope,
            bsz,
            seq_len,
        )
    }

    pub(crate) fn apply_rope(
        &self,
        xq: Tensor,
        xk: Tensor,
        rope: RopeSlice<'_>,
        bsz: usize,
        seq_len: usize,
    ) -> Result<(Tensor, Tensor)> {
        let to_bhtd = |t: Tensor, heads: usize| -> Result<Tensor> {
            if seq_len == 1 {
                Ok(t.contiguous()?.reshape((bsz, heads, 1, self.head_dim))?)
            } else {
                Ok(t.transpose(1, 2)?.contiguous()?)
            }
        };
        if let (Some(ch), Some(sh)) = (rope.cos_half, rope.sin_half) {
            if !xq.track_op() && !xk.track_op() {
                let q_bhtd = to_bhtd(xq, self.n_heads)?;
                let k_bhtd = to_bhtd(xk, self.n_kv_heads)?;
                return apply_rope_fused_bhtd(&q_bhtd, &k_bhtd, ch, sh);
            }
        }
        let (q_rot, k_rot) = apply_rotary_pos_emb(&xq, &xk, rope.cos, rope.sin)?;
        Ok((
            to_bhtd(q_rot, self.n_heads)?,
            to_bhtd(k_rot, self.n_kv_heads)?,
        ))
    }
}

enum CacheTarget<'a> {
    None,
    Slot(&'a mut Option<(Tensor, Tensor)>),
    Preallocated(&'a mut KvCache, usize),
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Tensor};
    use candle_nn::{VarBuilder, VarMap};

    use super::*;
    use crate::rope::precompute_freqs_cis;

    #[test]
    fn attention_padding_mask_isolates_masked_positions() {
        let device = Device::Cpu;
        let mut cfg = RustralConfig::new(32, 1, false);
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 8;
        cfg.max_position_embeddings = 32;

        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let attn = Attention::load(&cfg, vb).unwrap();
        let (cos, sin) = precompute_freqs_cis(8, 32, cfg.rope_theta, None, &device).unwrap();
        let cos4 = cos.narrow(0, 0, 4).unwrap();
        let sin4 = sin.narrow(0, 0, 4).unwrap();

        let x1 = Tensor::randn(0.0_f32, 1.0_f32, (1, 4, 32), &device).unwrap();
        let pad_perturbation = Tensor::cat(
            &[
                &Tensor::randn(0.0_f32, 10.0_f32, (1, 1, 32), &device).unwrap(),
                &Tensor::zeros((1, 3, 32), DType::F32, &device).unwrap(),
            ],
            1,
        )
        .unwrap();
        let x2 = (&x1 + &pad_perturbation).unwrap();
        // Position 0 is masked out; positions 1..4 should ignore position 0's content.
        let mask = Tensor::new(&[[0_u8, 1, 1, 1]], &device).unwrap();

        let out1 = attn.forward(&x1, &cos4, &sin4, None, Some(&mask)).unwrap();
        let out2 = attn.forward(&x2, &cos4, &sin4, None, Some(&mask)).unwrap();
        let tail_diff: f32 = (&out1.narrow(1, 1, 3).unwrap() - &out2.narrow(1, 1, 3).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar()
            .unwrap();
        assert!(
            tail_diff < 1e-5,
            "masked key leaked into later queries (max diff {tail_diff})"
        );
    }
}
