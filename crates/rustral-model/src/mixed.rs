//! Step-scoped mixed-precision weight casting for [`RustralModel`].
//!
//! Casts trainable master weights (typically `F32`) to a lower-precision compute dtype (`BF16` or
//! `F16`) once per micro-step while keeping autograd edges intact via `Tensor::to_dtype`, so
//! gradients flow back into the underlying `F32` master `Var`s. `RmsNorm` weights remain in their
//! master dtype because RMSNorm always accumulates in `F32`.

use candle_core::DType;
use candle_nn::{Embedding, Linear};

use crate::attention::Attention;
use crate::error::Result;
use crate::lora::{LoraAdapter, LoraLinear};
use crate::mlp::{FeedForward, Mlp, MoeFeedForward};
use crate::model::{DecoderLayer, RustralModel};

fn cast_linear(linear: &Linear, dtype: DType) -> Result<Linear> {
    let w = if linear.weight().dtype() == dtype {
        linear.weight().clone()
    } else {
        linear.weight().to_dtype(dtype)?
    };
    let b = match linear.bias() {
        Some(bias) if bias.dtype() == dtype => Some(bias.clone()),
        Some(bias) => Some(bias.to_dtype(dtype)?),
        None => None,
    };
    Ok(Linear::new(w, b))
}

fn cast_lora_linear(ll: &LoraLinear, dtype: DType) -> Result<LoraLinear> {
    let base = cast_linear(&ll.base, dtype)?;
    let lora = match &ll.lora {
        Some(adapter) => Some(LoraAdapter {
            a: cast_linear(&adapter.a, dtype)?,
            b: cast_linear(&adapter.b, dtype)?,
            scaling: adapter.scaling,
        }),
        None => None,
    };
    Ok(LoraLinear { base, lora })
}

fn cast_feed_forward(ff: &FeedForward, dtype: DType) -> Result<FeedForward> {
    Ok(FeedForward {
        gate_proj: cast_lora_linear(&ff.gate_proj, dtype)?,
        up_proj: cast_lora_linear(&ff.up_proj, dtype)?,
        down_proj: cast_lora_linear(&ff.down_proj, dtype)?,
    })
}

fn cast_mlp(mlp: &Mlp, dtype: DType) -> Result<Mlp> {
    match mlp {
        Mlp::Dense(ff) => Ok(Mlp::Dense(cast_feed_forward(ff, dtype)?)),
        Mlp::Moe(moe) => {
            let mut experts = Vec::with_capacity(moe.experts.len());
            for expert in &moe.experts {
                experts.push(cast_feed_forward(expert, dtype)?);
            }
            Ok(Mlp::Moe(MoeFeedForward {
                gate: cast_lora_linear(&moe.gate, dtype)?,
                experts,
                num_experts: moe.num_experts,
                num_experts_per_tok: moe.num_experts_per_tok,
                norm_topk_prob: moe.norm_topk_prob,
                router_aux_loss_coef: moe.router_aux_loss_coef,
            }))
        }
    }
}

fn cast_attention(attn: &Attention, dtype: DType) -> Result<Attention> {
    Ok(Attention {
        q_proj: cast_lora_linear(&attn.q_proj, dtype)?,
        k_proj: cast_lora_linear(&attn.k_proj, dtype)?,
        v_proj: cast_lora_linear(&attn.v_proj, dtype)?,
        o_proj: cast_lora_linear(&attn.o_proj, dtype)?,
        qkv_fused: None,
        // QK RMSNorm always accumulates in F32; keep master F32 weights to avoid round-trip casts.
        q_norm: attn.q_norm.clone(),
        k_norm: attn.k_norm.clone(),
        n_heads: attn.n_heads,
        n_kv_heads: attn.n_kv_heads,
        n_rep: attn.n_rep,
        head_dim: attn.head_dim,
        attn_chunk_size: attn.attn_chunk_size,
    })
}

fn cast_decoder_layer(layer: &DecoderLayer, dtype: DType) -> Result<DecoderLayer> {
    Ok(DecoderLayer {
        self_attn: cast_attention(&layer.self_attn, dtype)?,
        input_layernorm: layer.input_layernorm.clone(),
        post_attention_layernorm: layer.post_attention_layernorm.clone(),
        mlp: cast_mlp(&layer.mlp, dtype)?,
    })
}

impl RustralModel {
    /// Returns a step-local view of this model with embedding and linear weights cast to
    /// `compute_dtype` once (caching tied `embed_tokens` / `lm_head` casts across the step).
    ///
    /// Autograd edges through `Tensor::to_dtype` remain attached to the underlying master `Var`s,
    /// so `backward()` accumulates `F32` gradients directly into the master parameters.
    /// `RmsNorm` weights stay in their master dtype (`F32`) because normalization accumulates in
    /// `F32`. When weights already match `compute_dtype`, this is a zero-copy handle clone.
    pub fn cast_for_step(&self, compute_dtype: DType) -> Result<Self> {
        let embed_w = if self.embed_tokens.embeddings().dtype() == compute_dtype {
            self.embed_tokens.embeddings().clone()
        } else {
            self.embed_tokens.embeddings().to_dtype(compute_dtype)?
        };
        let embed_tokens = Embedding::new(embed_w.clone(), self.config.hidden_size);
        let lm_head = if self.config.tie_word_embeddings {
            Linear::new(embed_w, None)
        } else {
            cast_linear(&self.lm_head, compute_dtype)?
        };

        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            layers.push(cast_decoder_layer(layer, compute_dtype)?);
        }

        Ok(Self {
            config: self.config.clone(),
            embed_tokens,
            layers,
            norm: self.norm.clone(),
            lm_head,
            freqs_cos: self.freqs_cos.clone(),
            freqs_sin: self.freqs_sin.clone(),
            freqs_cos_half: self.freqs_cos_half.clone(),
            freqs_sin_half: self.freqs_sin_half.clone(),
            device: self.device.clone(),
        })
    }
}
