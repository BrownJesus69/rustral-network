//! Grouped-Query Attention (GQA) with QK RMSNorm, RoPE, and KV caching.

use candle_core::{DType, Device, Tensor, D};
use candle_nn::{ops::softmax, VarBuilder};

use crate::config::RustralConfig;
use crate::error::{ModelError, Result};
use crate::lora::LoraLinear;
use crate::norm::RmsNorm;
use crate::rope::apply_rotary_pos_emb;

/// Per-layer key/value cache holding `(k, v)` tensors of shape `[B, T_past, n_kv_heads, head_dim]`.
#[derive(Debug, Clone)]
pub struct KvCache {
    layers: Vec<Option<(Tensor, Tensor)>>,
}

impl KvCache {
    /// Creates an empty KV cache for `num_layers` transformer blocks.
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: vec![None; num_layers],
        }
    }

    /// Returns the number of cached sequence positions (0 if empty).
    pub fn seq_len(&self) -> Result<usize> {
        match self.layers.first().and_then(|slot| slot.as_ref()) {
            Some((k, _)) => Ok(k.dim(1)?),
            None => Ok(0),
        }
    }

    /// Returns the number of layer slots in this cache.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Returns an immutable slice of per-layer cache entries.
    pub fn layers(&self) -> &[Option<(Tensor, Tensor)>] {
        &self.layers
    }

    /// Returns a mutable slice of per-layer cache entries.
    pub fn layers_mut(&mut self) -> &mut [Option<(Tensor, Tensor)>] {
        &mut self.layers
    }

    /// Clears all cached key/value tensors while retaining layer capacity.
    pub fn clear(&mut self) {
        for slot in &mut self.layers {
            *slot = None;
        }
    }
}

/// Repeats key/value heads `n_rep` times along the head dimension using `expand` + `reshape`.
///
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
    q_proj: LoraLinear,
    k_proj: LoraLinear,
    v_proj: LoraLinear,
    o_proj: LoraLinear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    n_heads: usize,
    n_kv_heads: usize,
    n_rep: usize,
    head_dim: usize,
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
        let q_norm = RmsNorm::load(head_dim, config.rms_norm_eps, vb.pp("q_norm"))?;
        let k_norm = RmsNorm::load(head_dim, config.rms_norm_eps, vb.pp("k_norm"))?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            n_heads,
            n_kv_heads,
            n_rep,
            head_dim,
        })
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
        let (bsz, seq_len, _) = x.dims3()?;

        let xq = self
            .q_proj
            .forward(x)?
            .reshape((bsz, seq_len, self.n_heads, self.head_dim))?;
        let xk = self
            .k_proj
            .forward(x)?
            .reshape((bsz, seq_len, self.n_kv_heads, self.head_dim))?;
        let xv = self
            .v_proj
            .forward(x)?
            .reshape((bsz, seq_len, self.n_kv_heads, self.head_dim))?;

        let xq = self.q_norm.forward(&xq)?;
        let xk = self.k_norm.forward(&xk)?;

        let (xq, mut xk) = apply_rotary_pos_emb(&xq, &xk, cos, sin)?;
        let mut xv = xv;

        let past_len = if let Some(slot) = layer_cache {
            let past_len = if let Some((past_k, past_v)) = slot.as_ref() {
                let p_len = past_k.dim(1)?;
                xk = Tensor::cat(&[past_k, &xk], 1)?;
                xv = Tensor::cat(&[past_v, &xv], 1)?;
                p_len
            } else {
                0
            };
            *slot = Some((xk.clone(), xv.clone()));
            past_len
        } else {
            0
        };

        let total_len = past_len + seq_len;

        let xq = xq.transpose(1, 2)?.contiguous()?;
        let xk = repeat_kv(&xk, self.n_rep)?.transpose(1, 2)?.contiguous()?;
        let xv = repeat_kv(&xv, self.n_rep)?.transpose(1, 2)?.contiguous()?;

        let scale = (self.head_dim as f64).sqrt();
        let mut scores = (xq
            .matmul(&xk.transpose(2, 3)?.contiguous()?)?
            .to_dtype(DType::F32)?
            / scale)?;

        if seq_len > 1 {
            let causal = build_causal_mask(seq_len, total_len, past_len, x.device())?;
            scores = scores.broadcast_add(&causal)?;
        }

        if let Some(mask) = attention_mask {
            let (mask_b, mask_t) = mask.dims2()?;
            if mask_b != bsz || mask_t != total_len {
                return Err(ModelError::InvalidShape {
                    expected: format!("[{bsz}, {total_len}]"),
                    actual: format!("[{mask_b}, {mask_t}]"),
                });
            }
            let mask_f32 = mask.to_dtype(DType::F32)?;
            let pad_bias = (((mask_f32.neg()? + 1.0)? * -1e9_f64)?)
                .unsqueeze(1)?
                .unsqueeze(2)?;
            scores = scores.broadcast_add(&pad_bias)?;
        }

        let attn_probs = softmax(&scores, D::Minus1)?.to_dtype(xq.dtype())?;
        let output = attn_probs.matmul(&xv)?;
        let output = output.transpose(1, 2)?.contiguous()?.reshape((
            bsz,
            seq_len,
            self.n_heads * self.head_dim,
        ))?;

        self.o_proj.forward(&output)
    }
}

fn build_causal_mask(
    seq_len: usize,
    total_len: usize,
    past_len: usize,
    device: &Device,
) -> Result<Tensor> {
    let mut data = vec![0.0_f32; seq_len * total_len];
    for q_idx in 0..seq_len {
        let max_key = past_len + q_idx;
        let row_offset = q_idx * total_len;
        for k_idx in (max_key + 1)..total_len {
            data[row_offset + k_idx] = f32::NEG_INFINITY;
        }
    }
    Ok(Tensor::from_vec(data, (1, 1, seq_len, total_len), device)?)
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
