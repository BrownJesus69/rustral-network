//! Coarse per-op forward profiler for [`RustralModel`].

use std::time::Instant;

use candle_core::{DType, Module, Tensor, D};
use candle_nn::ops::{softmax, softmax_last_dim};

use crate::attention::{Attention, KvCache};
use crate::error::{ModelError, Result};
use crate::mask::cached_causal_mask;
use crate::model::{ModelOutput, RustralModel};
use crate::rope::RopeSlice;

/// Per-sub-block forward wall-time breakdown (in milliseconds) summed across all layers for one
/// forward pass, measured with `Device::synchronize()` around each sub-block.
#[derive(Debug, Clone, Default)]
pub struct LayerBreakdown {
    /// Token embedding lookup time (ms).
    pub embed_ms: f64,
    /// Pre-attention RMSNorm time summed across layers (ms).
    pub input_norm_ms: f64,
    /// Total self-attention time summed across layers (ms).
    pub attention_ms: f64,
    /// Attention Q/K/V projection time summed across layers (ms).
    pub attn_qkv_ms: f64,
    /// Attention QK-norm + RoPE + KV transpose time summed across layers (ms).
    pub attn_qk_norm_rope_ms: f64,
    /// Attention score matmul + mask + softmax + value matmul time summed across layers (ms).
    pub attn_scores_softmax_ms: f64,
    /// Attention output projection (`o_proj`) time summed across layers (ms).
    pub attn_out_proj_ms: f64,
    /// Post-attention RMSNorm time summed across layers (ms).
    pub post_norm_ms: f64,
    /// MLP (SwiGLU or MoE) time summed across layers (ms).
    pub mlp_ms: f64,
    /// Final RMSNorm time (ms).
    pub final_norm_ms: f64,
    /// Output `lm_head` projection time (ms).
    pub lm_head_ms: f64,
}

impl LayerBreakdown {
    /// Returns the total timed forward duration across all top-level blocks (ms).
    pub fn total_ms(&self) -> f64 {
        self.embed_ms
            + self.input_norm_ms
            + self.attention_ms
            + self.post_norm_ms
            + self.mlp_ms
            + self.final_norm_ms
            + self.lm_head_ms
    }

    /// Formats a compact single-line breakdown with percentages.
    pub fn format_summary(&self) -> String {
        let total = self.total_ms().max(1e-9);
        let pct = |v: f64| 100.0 * v / total;
        format!(
            "total={:.2}ms | embed={:.2}ms ({:.1}%) | norms={:.2}ms ({:.1}%: in={:.2}, post={:.2}, final={:.2}) | attn={:.2}ms ({:.1}%: qkv={:.2}, qknorm+rope={:.2}, sdpa={:.2}, oproj={:.2}) | mlp={:.2}ms ({:.1}%) | lm_head={:.2}ms ({:.1}%)",
            total,
            self.embed_ms,
            pct(self.embed_ms),
            self.input_norm_ms + self.post_norm_ms + self.final_norm_ms,
            pct(self.input_norm_ms + self.post_norm_ms + self.final_norm_ms),
            self.input_norm_ms,
            self.post_norm_ms,
            self.final_norm_ms,
            self.attention_ms,
            pct(self.attention_ms),
            self.attn_qkv_ms,
            self.attn_qk_norm_rope_ms,
            self.attn_scores_softmax_ms,
            self.attn_out_proj_ms,
            self.mlp_ms,
            pct(self.mlp_ms),
            self.lm_head_ms,
            pct(self.lm_head_ms),
        )
    }
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

impl Attention {
    pub(crate) fn forward_profiled(
        &self,
        x: &Tensor,
        rope: RopeSlice<'_>,
        attention_mask: Option<&Tensor>,
        bd: &mut LayerBreakdown,
    ) -> Result<Tensor> {
        let dev = x.device();
        let (bsz, seq_len, _) = x.dims3()?;

        dev.synchronize()?;
        let t0 = Instant::now();
        let (xq, xk, xv) = self.project_qkv(x, bsz, seq_len)?;
        dev.synchronize()?;
        let qkv_ms = elapsed_ms(t0);

        let t1 = Instant::now();
        let xq = self.q_norm.forward(&xq)?;
        let xk = self.k_norm.forward(&xk)?;
        let (xq_bhtd, xk_bhtd) = self.apply_rope(xq, xk, rope, bsz, seq_len)?;
        let xv_bhtd = if seq_len == 1 {
            xv.contiguous()?
                .reshape((bsz, self.n_kv_heads, 1, self.head_dim))?
        } else {
            xv.transpose(1, 2)?.contiguous()?
        };
        dev.synchronize()?;
        let qk_rope_ms = elapsed_ms(t1);

        let t2 = Instant::now();
        let total_len = seq_len;
        let output = self.compute_sdpa(&xq_bhtd, &xk_bhtd, &xv_bhtd, 0, attention_mask)?;
        let output = if seq_len == 1 {
            output.reshape((bsz, 1, self.n_heads * self.head_dim))?
        } else {
            output.transpose(1, 2)?.contiguous()?.reshape((
                bsz,
                seq_len,
                self.n_heads * self.head_dim,
            ))?
        };
        let _ = total_len;
        dev.synchronize()?;
        let sdpa_ms = elapsed_ms(t2);

        let t3 = Instant::now();
        let out = self.o_proj.forward(&output)?;
        dev.synchronize()?;
        let oproj_ms = elapsed_ms(t3);

        bd.attn_qkv_ms += qkv_ms;
        bd.attn_qk_norm_rope_ms += qk_rope_ms;
        bd.attn_scores_softmax_ms += sdpa_ms;
        bd.attn_out_proj_ms += oproj_ms;
        bd.attention_ms += qkv_ms + qk_rope_ms + sdpa_ms + oproj_ms;
        Ok(out)
    }

    pub(crate) fn compute_sdpa_eager(
        &self,
        xq_bhtd: &Tensor,
        xk_bhtd: &Tensor,
        xv_bhtd: &Tensor,
        past_len: usize,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (bsz, _, seq_len, _) = xq_bhtd.dims4()?;
        let total_len = xk_bhtd.dim(2)?;
        let scale = (self.head_dim as f64).sqrt();
        let raw_scores = if self.n_rep > 1 {
            let q_gqa =
                xq_bhtd.reshape((bsz, self.n_kv_heads, self.n_rep * seq_len, self.head_dim))?;
            q_gqa.matmul(&xk_bhtd.transpose(2, 3)?)?.reshape((
                bsz,
                self.n_heads,
                seq_len,
                total_len,
            ))?
        } else {
            xq_bhtd.matmul(&xk_bhtd.transpose(2, 3)?)?
        };
        let mut scores = (raw_scores.to_dtype(DType::F32)? / scale)?;

        if seq_len > 1 {
            let causal = cached_causal_mask(seq_len, total_len, past_len, xq_bhtd.device())?;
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

        let n_score_rows = bsz * self.n_heads * seq_len;
        let attn_probs = if !scores.track_op() && n_score_rows >= 64 {
            softmax_last_dim(&scores.contiguous()?)?
        } else {
            softmax(&scores, D::Minus1)?
        }
        .to_dtype(xq_bhtd.dtype())?;

        if self.n_rep > 1 {
            let probs_gqa =
                attn_probs.reshape((bsz, self.n_kv_heads, self.n_rep * seq_len, total_len))?;
            Ok(probs_gqa
                .matmul(xv_bhtd)?
                .reshape((bsz, self.n_heads, seq_len, self.head_dim))?)
        } else {
            Ok(attn_probs.matmul(xv_bhtd)?)
        }
    }
}

impl RustralModel {
    /// Runs a full causal LM forward pass while measuring synchronized wall time per sub-block.
    ///
    /// Intended for single-step profiling (`--profile`); does not alter numerical results.
    pub fn forward_profiled(
        &self,
        input_ids: &Tensor,
        attention_mask: Option<&Tensor>,
        cache: Option<&mut KvCache>,
        train: bool,
    ) -> Result<(ModelOutput, LayerBreakdown)> {
        if cache.is_some() {
            let out = self.forward(input_ids, attention_mask, cache, train)?;
            return Ok((out, LayerBreakdown::default()));
        }
        let (_bsz, seq_len) = input_ids.dims2()?;
        if seq_len == 0 {
            return Err(ModelError::InvalidInput(
                "input_ids sequence length must be > 0".to_string(),
            ));
        }
        if seq_len > self.config.max_position_embeddings {
            return Err(ModelError::InvalidInput(format!(
                "sequence length {seq_len} exceeds max_position_embeddings ({})",
                self.config.max_position_embeddings
            )));
        }

        let dev = &self.device;
        let mut bd = LayerBreakdown::default();

        let cos = self.freqs_cos.narrow(0, 0, seq_len)?;
        let sin = self.freqs_sin.narrow(0, 0, seq_len)?;
        let cos_half = self.freqs_cos_half.narrow(0, 0, seq_len)?;
        let sin_half = self.freqs_sin_half.narrow(0, 0, seq_len)?;
        let rope = RopeSlice {
            cos: &cos,
            sin: &sin,
            cos_half: Some(&cos_half),
            sin_half: Some(&sin_half),
        };

        dev.synchronize()?;
        let t_emb = Instant::now();
        let mut hidden = self.embed_tokens.forward(input_ids)?;
        dev.synchronize()?;
        bd.embed_ms = elapsed_ms(t_emb);

        let mut aux_loss = Tensor::zeros((), DType::F32, dev)?;
        for layer in &self.layers {
            let t_in = Instant::now();
            let normed = layer.input_layernorm.forward(&hidden)?;
            dev.synchronize()?;
            bd.input_norm_ms += elapsed_ms(t_in);

            let attn_out =
                layer
                    .self_attn
                    .forward_profiled(&normed, rope, attention_mask, &mut bd)?;
            hidden = (&hidden + attn_out)?;

            dev.synchronize()?;
            let t_pn = Instant::now();
            let mlp_in = layer.post_attention_layernorm.forward(&hidden)?;
            dev.synchronize()?;
            bd.post_norm_ms += elapsed_ms(t_pn);

            let t_mlp = Instant::now();
            let (mlp_out, layer_aux) = layer.mlp.forward(&mlp_in, train)?;
            hidden = (&hidden + mlp_out)?;
            if self.config.use_moe && train && self.config.router_aux_loss_coef > 0.0 {
                aux_loss = (aux_loss + layer_aux)?;
            }
            dev.synchronize()?;
            bd.mlp_ms += elapsed_ms(t_mlp);
        }

        let t_fn = Instant::now();
        let hidden = self.norm.forward(&hidden)?;
        dev.synchronize()?;
        bd.final_norm_ms = elapsed_ms(t_fn);

        let t_lm = Instant::now();
        let logits = self.lm_head.forward(&hidden)?;
        dev.synchronize()?;
        bd.lm_head_ms = elapsed_ms(t_lm);

        Ok((
            ModelOutput {
                logits,
                aux_loss,
                hidden,
            },
            bd,
        ))
    }
}
