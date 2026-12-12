//! Rotary Position Embeddings (RoPE) with optional YaRN frequency scaling.

use std::f64::consts::PI;

use candle_core::{DType, Device, Tensor, D};

use crate::config::RopeScaling;
use crate::error::{ModelError, Result};

/// Precomputes the `[end, head_dim]` cosine and sine tables for RoPE (with optional YaRN scaling).
///
/// The returned `(cos, sin)` tensors are stored in `F32` on `device`, with the two halves
/// concatenated along the last dimension and scaled by `attention_factor`.
pub fn precompute_freqs_cis(
    head_dim: usize,
    end: usize,
    theta: f64,
    rope_scaling: Option<&RopeScaling>,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    if head_dim == 0 || head_dim % 2 != 0 {
        return Err(ModelError::InvalidConfig(format!(
            "head_dim ({head_dim}) must be a positive even integer"
        )));
    }
    if end == 0 {
        return Err(ModelError::InvalidConfig(
            "rope table length `end` must be > 0".to_string(),
        ));
    }

    let half = head_dim / 2;
    let mut freqs: Vec<f64> = (0..half)
        .map(|i| {
            let exp = (2 * i) as f64 / head_dim as f64;
            1.0 / theta.powf(exp)
        })
        .collect();

    let mut attn_factor = 1.0_f64;
    if let Some(scaling) = rope_scaling {
        attn_factor = scaling.attention_factor;
        let orig_max = scaling.original_max_position_embeddings as f64;
        if (end as f64) / orig_max > 1.0 {
            let inv_dim = |b: f64| -> f64 {
                ((head_dim as f64) * (orig_max / (b * 2.0 * PI)).ln()) / (2.0 * theta.ln())
            };
            // Reference YaRN ramp boundaries:
            // low  = max(floor(inv_dim(beta_fast)), 0)
            // high = min(ceil(inv_dim(beta_slow)), dim // 2 - 1)
            let low = inv_dim(scaling.beta_fast).floor().max(0.0);
            let high = inv_dim(scaling.beta_slow).ceil().min((half - 1) as f64);
            let span = (high - low).max(0.001);
            for (i, freq) in freqs.iter_mut().enumerate() {
                let ramp = (((i as f64) - low) / span).clamp(0.0, 1.0);
                *freq *= 1.0 - ramp + ramp / scaling.factor;
            }
        }
    }

    let mut cos_data = vec![0.0_f32; end * head_dim];
    let mut sin_data = vec![0.0_f32; end * head_dim];
    let attn_factor_f32 = attn_factor as f32;

    for pos in 0..end {
        let pos_f = pos as f32;
        let row_offset = pos * head_dim;
        for (i, &freq) in freqs.iter().enumerate() {
            let angle = pos_f * (freq as f32);
            let c = angle.cos() * attn_factor_f32;
            let s = angle.sin() * attn_factor_f32;
            cos_data[row_offset + i] = c;
            cos_data[row_offset + half + i] = c;
            sin_data[row_offset + i] = s;
            sin_data[row_offset + half + i] = s;
        }
    }

    let cos = Tensor::from_vec(cos_data, (end, head_dim), device)?;
    let sin = Tensor::from_vec(sin_data, (end, head_dim), device)?;
    Ok((cos, sin))
}

fn rotate_half(x: &Tensor) -> Result<Tensor> {
    let last_dim = x.dim(D::Minus1)?;
    if last_dim % 2 != 0 {
        return Err(ModelError::InvalidShape {
            expected: "even last dimension".to_string(),
            actual: format!("{last_dim}"),
        });
    }
    let half = last_dim / 2;
    let first = x.narrow(D::Minus1, 0, half)?;
    let second = x.narrow(D::Minus1, half, half)?;
    let neg_second = second.neg()?;
    Ok(Tensor::cat(&[&neg_second, &first], D::Minus1)?)
}

/// Borrowed RoPE cos/sin slices for a forward call, with optional pre-sliced `[T, head_dim / 2]`
/// tables for candle's fused `rotary_emb::rope`.
#[derive(Clone, Copy)]
pub(crate) struct RopeSlice<'a> {
    pub(crate) cos: &'a Tensor,
    pub(crate) sin: &'a Tensor,
    pub(crate) cos_half: Option<&'a Tensor>,
    pub(crate) sin_half: Option<&'a Tensor>,
}

/// Applies rotary position embeddings using candle's fused `rotary_emb::rope` on `[B, H, T, D]`
/// tensors with pre-sliced `[T, head_dim / 2]` `cos_half`/`sin_half` tables.
///
/// Only valid for non-tracked inference tensors (no autograd backward).
pub(crate) fn apply_rope_fused_bhtd(
    q_bhtd: &Tensor,
    k_bhtd: &Tensor,
    cos_half: &Tensor,
    sin_half: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let q_dtype = q_bhtd.dtype();
    let k_dtype = k_bhtd.dtype();
    let q_f32 = q_bhtd.to_dtype(DType::F32)?.contiguous()?;
    let k_f32 = k_bhtd.to_dtype(DType::F32)?.contiguous()?;
    let cos_c = cos_half.to_dtype(DType::F32)?.contiguous()?;
    let sin_c = sin_half.to_dtype(DType::F32)?.contiguous()?;
    let q_out = candle_nn::rotary_emb::rope(&q_f32, &cos_c, &sin_c)?.to_dtype(q_dtype)?;
    let k_out = candle_nn::rotary_emb::rope(&k_f32, &cos_c, &sin_c)?.to_dtype(k_dtype)?;
    Ok((q_out, k_out))
}

/// Applies rotary position embeddings to query and key tensors using `rotate_half`.
///
/// Expected shapes:
/// - `q`: `[batch, seq_len, n_heads, head_dim]`
/// - `k`: `[batch, seq_len, n_kv_heads, head_dim]`
/// - `cos`, `sin`: `[seq_len, head_dim]`
pub fn apply_rotary_pos_emb(
    q: &Tensor,
    k: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let q_dtype = q.dtype();
    let k_dtype = k.dtype();

    let cos_b = match cos.rank() {
        2 => cos.unsqueeze(0)?.unsqueeze(2)?,
        3 => cos.unsqueeze(2)?,
        4 => cos.clone(),
        r => {
            return Err(ModelError::InvalidShape {
                expected: "rank 2, 3, or 4 cos tensor".to_string(),
                actual: format!("rank {r}"),
            });
        }
    };
    let sin_b = match sin.rank() {
        2 => sin.unsqueeze(0)?.unsqueeze(2)?,
        3 => sin.unsqueeze(2)?,
        4 => sin.clone(),
        r => {
            return Err(ModelError::InvalidShape {
                expected: "rank 2, 3, or 4 sin tensor".to_string(),
                actual: format!("rank {r}"),
            });
        }
    };

    let cos_f32 = cos_b.to_dtype(DType::F32)?;
    let sin_f32 = sin_b.to_dtype(DType::F32)?;

    let q_f32 = q.to_dtype(DType::F32)?;
    let k_f32 = k.to_dtype(DType::F32)?;

    let q_rot = rotate_half(&q_f32)?;
    let k_rot = rotate_half(&k_f32)?;

    let q_embed =
        (q_f32.broadcast_mul(&cos_f32)? + q_rot.broadcast_mul(&sin_f32)?)?.to_dtype(q_dtype)?;
    let k_embed =
        (k_f32.broadcast_mul(&cos_f32)? + k_rot.broadcast_mul(&sin_f32)?)?.to_dtype(k_dtype)?;

    Ok((q_embed, k_embed))
}
