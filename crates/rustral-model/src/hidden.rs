//! Hidden-state forward pass for chunked language-modeling head projection.

use candle_core::{DType, Module, Tensor};
use candle_nn::Linear;

use crate::attention::KvCache;
use crate::error::{ModelError, Result};
use crate::model::RustralModel;
use crate::rope::RopeSlice;

/// Post-norm hidden states and MoE auxiliary loss returned by [`RustralModel::forward_hidden`]
/// without materializing the full `[B, T, vocab_size]` logits tensor.
#[derive(Debug, Clone)]
pub struct HiddenOutput {
    /// Final post-norm hidden states of shape `[B, T, hidden_size]`.
    pub hidden: Tensor,
    /// Summed MoE router auxiliary loss across layers (scalar `F32`; `0.0` for dense models or eval).
    pub aux_loss: Tensor,
}

impl RustralModel {
    /// Returns a reference to the output language modeling head (`[vocab_size, hidden_size]`).
    pub fn lm_head(&self) -> &Linear {
        &self.lm_head
    }

    /// Runs the transformer backbone through the final RMSNorm without projecting through `lm_head`.
    ///
    /// Callers can chunk `hidden` along the sequence dimension and project through [`Self::lm_head`]
    /// to avoid materializing the full `[B, T, vocab_size]` logits tensor.
    pub fn forward_hidden(
        &self,
        input_ids: &Tensor,
        attention_mask: Option<&Tensor>,
        cache: Option<&mut KvCache>,
        train: bool,
    ) -> Result<HiddenOutput> {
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
        let cos_half = self.freqs_cos_half.narrow(0, start_pos, seq_len)?;
        let sin_half = self.freqs_sin_half.narrow(0, start_pos, seq_len)?;
        let rope = RopeSlice {
            cos: &cos,
            sin: &sin,
            cos_half: Some(&cos_half),
            sin_half: Some(&sin_half),
        };

        let mut hidden = self.embed_tokens.forward(input_ids)?;
        let mut aux_loss = Tensor::zeros((), DType::F32, &self.device)?;
        let mut cache = cache;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let kv_slot = cache.as_deref_mut().map(|kv| (kv, layer_idx));
            let (next_hidden, layer_aux) =
                layer.forward(&hidden, rope, kv_slot, attention_mask, train)?;
            hidden = next_hidden;
            if self.config.use_moe && train && self.config.router_aux_loss_coef > 0.0 {
                aux_loss = (aux_loss + layer_aux)?;
            }
        }

        let hidden = self.norm.forward(&hidden)?;
        Ok(HiddenOutput { hidden, aux_loss })
    }
}
