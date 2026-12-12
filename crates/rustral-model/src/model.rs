//! Top-level MiniMind / Rustral causal language model.

use std::collections::HashMap;

use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{embedding, linear_no_bias, Embedding, Linear, VarBuilder};

use crate::attention::{Attention, KvCache};
use crate::config::RustralConfig;
use crate::error::{ModelError, Result};
use crate::lora::{LoraConfig, LoraLinear};
use crate::mlp::Mlp;
use crate::norm::RmsNorm;
use crate::rope::precompute_freqs_cis;

/// Outputs returned by [`RustralModel::forward`] and [`RustralModel::forward_with_logits_to_keep`].
#[derive(Debug, Clone)]
pub struct ModelOutput {
    /// Vocabulary logits of shape `[B, T_kept, vocab_size]`.
    pub logits: Tensor,
    /// Summed MoE router auxiliary loss across layers (scalar `F32`; `0.0` for dense models or eval).
    pub aux_loss: Tensor,
    /// Final post-norm hidden states of shape `[B, T, hidden_size]`.
    pub hidden: Tensor,
}

#[derive(Debug, Clone)]
struct DecoderLayer {
    self_attn: Attention,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    mlp: Mlp,
}

impl DecoderLayer {
    fn load(config: &RustralConfig, vb: VarBuilder) -> Result<Self> {
        let self_attn = Attention::load(config, vb.pp("self_attn"))?;
        let input_layernorm = RmsNorm::load(
            config.hidden_size,
            config.rms_norm_eps,
            vb.pp("input_layernorm"),
        )?;
        let post_attention_layernorm = RmsNorm::load(
            config.hidden_size,
            config.rms_norm_eps,
            vb.pp("post_attention_layernorm"),
        )?;
        let mlp = Mlp::load(config, vb.pp("mlp"))?;
        Ok(Self {
            self_attn,
            input_layernorm,
            post_attention_layernorm,
            mlp,
        })
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        layer_cache: Option<&mut Option<(Tensor, Tensor)>>,
        attention_mask: Option<&Tensor>,
        train: bool,
    ) -> Result<(Tensor, Tensor)> {
        let residual = hidden_states;
        let normed = self.input_layernorm.forward(hidden_states)?;
        let attn_out = self
            .self_attn
            .forward(&normed, cos, sin, layer_cache, attention_mask)?;
        let hidden_states = (residual + attn_out)?;

        let mlp_in = self.post_attention_layernorm.forward(&hidden_states)?;
        let (mlp_out, aux_loss) = self.mlp.forward(&mlp_in, train)?;
        let hidden_states = (hidden_states + mlp_out)?;
        Ok((hidden_states, aux_loss))
    }
}

/// Rustral causal language model (Rust port of MiniMind).
///
/// Weight names match the HuggingFace / safetensors layout of the reference model:
/// - `model.embed_tokens.weight`
/// - `model.layers.{i}.self_attn.{q_proj,k_proj,v_proj,o_proj,q_norm,k_norm}.weight`
/// - `model.layers.{i}.{input_layernorm,post_attention_layernorm}.weight`
/// - `model.layers.{i}.mlp.{gate_proj,up_proj,down_proj}.weight` (dense) or
///   `model.layers.{i}.mlp.{gate,experts.{j}.{gate_proj,up_proj,down_proj}}.weight` (MoE)
/// - `model.norm.weight`
/// - `lm_head.weight` (reuses `model.embed_tokens.weight` when `tie_word_embeddings` is `true`)
#[derive(Debug, Clone)]
pub struct RustralModel {
    config: RustralConfig,
    embed_tokens: Embedding,
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
    lm_head: Linear,
    freqs_cos: Tensor,
    freqs_sin: Tensor,
    device: Device,
}

impl RustralModel {
    /// Constructs a [`RustralModel`] from `config` and loads/initializes weights from `vb`.
    ///
    /// When `config.tie_word_embeddings` is `true`, `lm_head` reuses the `model.embed_tokens.weight`
    /// tensor directly (so `lm_head.weight` does not need to be present in checkpoint files).
    pub fn new(config: &RustralConfig, vb: VarBuilder) -> Result<Self> {
        config.validate()?;
        let device = vb.device().clone();
        let model_vb = vb.pp("model");

        let embed_tokens = embedding(
            config.vocab_size,
            config.hidden_size,
            model_vb.pp("embed_tokens"),
        )?;

        let layers_vb = model_vb.pp("layers");
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for layer_idx in 0..config.num_hidden_layers {
            layers.push(DecoderLayer::load(config, layers_vb.pp(layer_idx))?);
        }

        let norm = RmsNorm::load(config.hidden_size, config.rms_norm_eps, model_vb.pp("norm"))?;

        let lm_head = if config.tie_word_embeddings {
            Linear::new(embed_tokens.embeddings().clone(), None)
        } else {
            linear_no_bias(config.hidden_size, config.vocab_size, vb.pp("lm_head"))?
        };

        let (freqs_cos, freqs_sin) = precompute_freqs_cis(
            config.head_dim,
            config.max_position_embeddings,
            config.rope_theta,
            config.rope_scaling.as_ref(),
            &device,
        )?;

        Ok(Self {
            config: config.clone(),
            embed_tokens,
            layers,
            norm,
            lm_head,
            freqs_cos,
            freqs_sin,
            device,
        })
    }

    /// Returns the model configuration.
    pub fn config(&self) -> &RustralConfig {
        &self.config
    }

    /// Returns the device on which the model weights reside.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Allocates an empty [`KvCache`] sized for this model's layer count.
    pub fn new_kv_cache(&self) -> KvCache {
        KvCache::new(self.layers.len())
    }

    /// Returns the precomputed `(freqs_cos, freqs_sin)` RoPE tables of shape
    /// `[max_position_embeddings, head_dim]`.
    pub fn rope_tables(&self) -> (&Tensor, &Tensor) {
        (&self.freqs_cos, &self.freqs_sin)
    }

    /// Attaches LoRA adapters to every square (`in_features == out_features`) attention/MLP linear
    /// layer, registering weights under `<module>.lora.{A,B}.weight` in `lora_vb`.
    pub fn apply_lora(&mut self, config: &LoraConfig, lora_vb: VarBuilder) -> Result<usize> {
        crate::lora::apply_lora_vb(self, config, lora_vb)
    }

    /// Collects all attached LoRA weights on CPU (`<module>.lora.{A.weight,B.weight,scaling}`).
    pub fn lora_tensors(&self, weight_dtype: Option<DType>) -> Result<HashMap<String, Tensor>> {
        crate::lora::collect_lora_tensors(self, weight_dtype)
    }

    pub(crate) fn visit_linears(
        &self,
        f: &mut impl FnMut(String, &LoraLinear) -> Result<()>,
    ) -> Result<()> {
        for (i, l) in self.layers.iter().enumerate() {
            l.self_attn
                .visit_linears(&format!("model.layers.{i}.self_attn"), f)?;
            l.mlp.visit_linears(&format!("model.layers.{i}.mlp"), f)?;
        }
        Ok(())
    }

    pub(crate) fn visit_linears_mut(
        &mut self,
        f: &mut impl FnMut(String, &mut LoraLinear) -> Result<()>,
    ) -> Result<()> {
        for (i, l) in self.layers.iter_mut().enumerate() {
            l.self_attn
                .visit_linears_mut(&format!("model.layers.{i}.self_attn"), f)?;
            l.mlp
                .visit_linears_mut(&format!("model.layers.{i}.mlp"), f)?;
        }
        Ok(())
    }

    /// Runs a full causal LM forward pass, computing logits for all sequence positions.
    ///
    /// - `input_ids`: `[B, T]` integer token IDs.
    /// - `attention_mask`: optional `[B, T_total]` 1/0 mask (1 = attend, 0 = pad).
    /// - `cache`: optional mutable [`KvCache`] updated in place with new keys and values.
    /// - `train`: enables MoE router auxiliary loss computation when `router_aux_loss_coef > 0`.
    pub fn forward(
        &self,
        input_ids: &Tensor,
        attention_mask: Option<&Tensor>,
        cache: Option<&mut KvCache>,
        train: bool,
    ) -> Result<ModelOutput> {
        self.forward_with_logits_to_keep(input_ids, attention_mask, cache, train, 0)
    }

    /// Runs a forward pass while projecting only the last `logits_to_keep` hidden positions
    /// through `lm_head` (or all positions when `logits_to_keep == 0`).
    pub fn forward_with_logits_to_keep(
        &self,
        input_ids: &Tensor,
        attention_mask: Option<&Tensor>,
        cache: Option<&mut KvCache>,
        train: bool,
        logits_to_keep: usize,
    ) -> Result<ModelOutput> {
        let (_bsz, seq_len) = input_ids.dims2()?;
        if seq_len == 0 {
            return Err(ModelError::InvalidInput(
                "input_ids sequence length must be > 0".to_string(),
            ));
        }

        let start_pos = if let Some(ref kv) = cache {
            if kv.num_layers() != self.layers.len() {
                return Err(ModelError::InvalidInput(format!(
                    "KvCache has {} layers, but model has {} layers",
                    kv.num_layers(),
                    self.layers.len()
                )));
            }
            kv.seq_len()?
        } else {
            0
        };

        if start_pos + seq_len > self.config.max_position_embeddings {
            return Err(ModelError::InvalidInput(format!(
                "sequence positions {}..{} exceed max_position_embeddings ({})",
                start_pos,
                start_pos + seq_len,
                self.config.max_position_embeddings
            )));
        }

        let cos = self.freqs_cos.narrow(0, start_pos, seq_len)?;
        let sin = self.freqs_sin.narrow(0, start_pos, seq_len)?;

        let mut hidden = self.embed_tokens.forward(input_ids)?;
        let mut aux_loss = Tensor::zeros((), DType::F32, &self.device)?;

        match cache {
            Some(kv) => {
                for (layer, slot) in self.layers.iter().zip(kv.layers_mut().iter_mut()) {
                    let (next_hidden, layer_aux) =
                        layer.forward(&hidden, &cos, &sin, Some(slot), attention_mask, train)?;
                    hidden = next_hidden;
                    if self.config.use_moe && train && self.config.router_aux_loss_coef > 0.0 {
                        aux_loss = (aux_loss + layer_aux)?;
                    }
                }
            }
            None => {
                for layer in &self.layers {
                    let (next_hidden, layer_aux) =
                        layer.forward(&hidden, &cos, &sin, None, attention_mask, train)?;
                    hidden = next_hidden;
                    if self.config.use_moe && train && self.config.router_aux_loss_coef > 0.0 {
                        aux_loss = (aux_loss + layer_aux)?;
                    }
                }
            }
        }

        let hidden = self.norm.forward(&hidden)?;
        let logits_input = if logits_to_keep == 0 || logits_to_keep >= seq_len {
            hidden.clone()
        } else {
            hidden.narrow(1, seq_len - logits_to_keep, logits_to_keep)?
        };
        let logits = self.lm_head.forward(&logits_input)?;

        Ok(ModelOutput {
            logits,
            aux_loss,
            hidden,
        })
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Tensor};
    use candle_nn::{VarBuilder, VarMap};

    use super::*;
    use crate::loss::causal_lm_loss;

    #[test]
    fn moe_top1_router_receives_nonzero_gradients_for_every_layer() {
        let device = Device::Cpu;
        let mut cfg = RustralConfig::new(32, 2, true);
        cfg.vocab_size = 64;
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 8;
        cfg.intermediate_size = 64;
        cfg.moe_intermediate_size = 64;
        cfg.max_position_embeddings = 64;
        cfg.num_experts = 4;
        cfg.num_experts_per_tok = 1;
        cfg.norm_topk_prob = true;
        // Disable aux loss so gradients into gate.weight MUST come from the straight-through path.
        cfg.router_aux_loss_coef = 0.0;

        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let model = RustralModel::new(&cfg, vb).unwrap();

        let input_ids = Tensor::new(
            &[[3_i64, 7, 11, 15, 19, 23], [5, 9, 13, 17, 21, 25]],
            &device,
        )
        .unwrap();
        let out = model.forward(&input_ids, None, None, true).unwrap();
        let loss = causal_lm_loss(&out.logits, &input_ids).unwrap();
        let grads = loss.backward().unwrap();

        let data = varmap.data().lock().unwrap();
        for layer_idx in 0..cfg.num_hidden_layers {
            let key = format!("model.layers.{layer_idx}.mlp.gate.weight");
            let var = data
                .get(&key)
                .unwrap_or_else(|| panic!("missing parameter {key}"));
            let grad = grads
                .get(var.as_tensor())
                .unwrap_or_else(|| panic!("missing gradient for {key}"));
            let max_abs: f32 = grad
                .abs()
                .unwrap()
                .flatten_all()
                .unwrap()
                .max(0)
                .unwrap()
                .to_scalar()
                .unwrap();
            assert!(
                max_abs > 0.0 && max_abs.is_finite(),
                "expected finite non-zero router gradient for {key}, got {max_abs}"
            );
        }
    }

    #[test]
    fn tied_embeddings_works_when_lm_head_absent() {
        let device = Device::Cpu;
        let mut cfg = RustralConfig::new(32, 1, false);
        cfg.vocab_size = 64;
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 8;
        cfg.intermediate_size = 64;
        cfg.max_position_embeddings = 64;
        cfg.tie_word_embeddings = true;

        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let model = RustralModel::new(&cfg, vb).unwrap();

        let data = varmap.data().lock().unwrap();
        assert!(data.contains_key("model.embed_tokens.weight"));
        assert!(!data.contains_key("lm_head.weight"));
        drop(data);

        let input_ids = Tensor::new(&[[1_i64, 2, 3, 4]], &device).unwrap();
        let out = model.forward(&input_ids, None, None, false).unwrap();
        assert_eq!(out.logits.dims(), &[1, 4, 64]);
    }
}
