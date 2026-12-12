//! Per-decoder-layer activation checkpointing with explicit recomputation backward.
use crate::{
    error::{ModelError, Result},
    model::{DecoderLayer, ModelOutput, RustralModel},
    norm::RmsNorm,
    rope::RopeSlice,
};
use candle_core::{backprop::GradStore, DType, Module, Tensor, Var};
use candle_nn::Linear;
use std::cell::Cell;
use std::collections::HashSet;

thread_local! { static ENABLED: Cell<bool> = const { Cell::new(false) }; }
/// Enables layer activation checkpointing for causal-LM training on the current thread.
pub fn set_enabled(enabled: bool) {
    ENABLED.set(enabled);
}
/// Returns whether the current thread requests layer activation checkpointing.
pub fn enabled() -> bool {
    ENABLED.get()
}

/// Saved boundary activations and original parameter handles for one training micro-batch.
/// Consume this tape with [`Self::backward`] before updating model parameters.
pub struct CheckpointTape {
    model: RustralModel,
    embedding: Tensor,
    boundaries: Vec<Tensor>,
    auxiliary: Vec<Option<Tensor>>,
    cos: Tensor,
    sin: Tensor,
    mask: Option<Tensor>,
    parameters: Vec<Tensor>,
}

fn parameters(model: &RustralModel) -> Result<Vec<Tensor>> {
    let mut seen = HashSet::new();
    let mut leaves = Vec::new();
    let mut collect = |weight: &Tensor| {
        for node in weight.sorted_nodes() {
            if node.is_variable() && seen.insert(node.id()) {
                leaves.push(node.clone());
            }
        }
    };
    collect(model.embed_tokens.embeddings());
    collect(model.lm_head.weight());
    collect(model.norm.weight());
    for layer in &model.layers {
        for norm in [
            &layer.input_layernorm,
            &layer.post_attention_layernorm,
            &layer.self_attn.q_norm,
            &layer.self_attn.k_norm,
        ] {
            collect(norm.weight());
        }
    }
    model.visit_linears(&mut |_, ll| {
        collect(ll.base.weight());
        if let Some(adapter) = &ll.lora {
            collect(adapter.a.weight());
            collect(adapter.b.weight());
        }
        Ok(())
    })?;
    Ok(leaves)
}

fn merge_parameters(dst: &mut GradStore, mut src: GradStore, parameters: &[Tensor]) -> Result<()> {
    // Candle also emits gradients for constants (e.g. masks and seed tensors).
    // Retaining these across recomputations would defeat activation checkpointing.
    for parameter in parameters {
        if let Some(gradient) = src.remove(parameter) {
            let gradient = match dst.get(parameter) {
                Some(previous) => (previous + gradient)?,
                None => gradient,
            };
            dst.insert(parameter, gradient);
        }
    }
    Ok(())
}
fn leaf(x: &Tensor) -> Result<Tensor> {
    Ok(Var::from_tensor(&x.detach())?.as_tensor().clone())
}
fn detach_linear(x: &Linear) -> Linear {
    Linear::new(x.weight().detach(), x.bias().map(Tensor::detach))
}
fn detach_norm(x: &RmsNorm) -> RmsNorm {
    RmsNorm::new(x.weight().detach(), x.eps())
}
fn detached(layer: &DecoderLayer) -> Result<DecoderLayer> {
    let mut layer = layer.clone();
    let mut detach = |_: String, ll: &mut crate::lora::LoraLinear| {
        ll.base = detach_linear(&ll.base);
        if let Some(adapter) = &mut ll.lora {
            adapter.a = detach_linear(&adapter.a);
            adapter.b = detach_linear(&adapter.b);
        }
        Ok(())
    };
    layer.self_attn.visit_linears_mut("", &mut detach)?;
    layer.mlp.visit_linears_mut("", &mut detach)?;
    layer.self_attn.qkv_fused = None;
    layer.self_attn.q_norm = detach_norm(&layer.self_attn.q_norm);
    layer.self_attn.k_norm = detach_norm(&layer.self_attn.k_norm);
    layer.input_layernorm = detach_norm(&layer.input_layernorm);
    layer.post_attention_layernorm = detach_norm(&layer.post_attention_layernorm);
    Ok(layer)
}
impl RustralModel {
    /// Runs a training forward pass keeping layer boundaries instead of internal tapes.
    /// Returns an explicit tape for recomputation backward; KV caching is not used.
    pub fn forward_checkpointed(
        &self,
        input_ids: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<(ModelOutput, CheckpointTape)> {
        let (_, t) = input_ids.dims2()?;
        if t == 0 || t > self.config.max_position_embeddings {
            return Err(ModelError::InvalidInput(
                "checkpoint sequence length is out of range".into(),
            ));
        }
        let cos = self.freqs_cos.narrow(0, 0, t)?;
        let sin = self.freqs_sin.narrow(0, 0, t)?;
        // Use identical full tables in the first pass and recomputation. Detached
        // weights and inputs ensure the first pass constructs no internal autograd tape.
        let rope = RopeSlice {
            cos: &cos,
            sin: &sin,
            cos_half: None,
            sin_half: None,
        };
        let embedding = self.embed_tokens.forward(input_ids)?;
        let mut boundaries = vec![leaf(&embedding)?];
        let mut auxiliary = Vec::with_capacity(self.layers.len());
        let mut aux_loss = Tensor::zeros((), DType::F32, &self.device)?;
        for (i, layer) in self.layers.iter().enumerate() {
            let (out, aux) = crate::norm::with_reference(|| {
                detached(layer)?.forward(&boundaries[i].detach(), rope, None, attention_mask, true)
            })?;
            boundaries.push(leaf(&out)?);
            if self.config.use_moe && self.config.router_aux_loss_coef > 0. {
                let aux = leaf(&aux)?;
                aux_loss = (aux_loss + &aux)?;
                auxiliary.push(Some(aux));
            } else {
                auxiliary.push(None);
            }
        }
        let last = boundaries
            .last()
            .ok_or_else(|| ModelError::InvalidInput("missing checkpoint boundary".into()))?;
        let hidden = self.norm.forward(last)?;
        let logits = self.lm_head.forward(&hidden)?;
        let output = ModelOutput {
            logits,
            hidden,
            aux_loss,
        };
        Ok((
            output,
            CheckpointTape {
                model: self.clone(),
                embedding,
                boundaries,
                auxiliary,
                cos,
                sin,
                mask: attention_mask.cloned(),
                parameters: parameters(self)?,
            },
        ))
    }
}
fn take_gradient(grads: &mut GradStore, x: &Tensor) -> Result<Tensor> {
    // A loss hook can disconnect a boundary, whose derivative is then exactly zero.
    Ok(match grads.remove(x) {
        Some(g) => g,
        None => x.zeros_like()?,
    })
}
impl CheckpointTape {
    /// Backpropagates a scalar loss (including any hook/accumulation scale), recomputes
    /// layers in reverse order, and sums parameter gradients into one GradStore.
    pub fn backward(self, loss: &Tensor) -> Result<GradStore> {
        let mut initial = loss.backward()?;
        let last = self
            .boundaries
            .last()
            .ok_or_else(|| ModelError::InvalidInput("missing checkpoint boundary".into()))?;
        let mut upstream = take_gradient(&mut initial, last)?;
        let aux_gradients = self
            .auxiliary
            .iter()
            .map(|aux| {
                aux.as_ref()
                    .map(|aux| take_gradient(&mut initial, aux))
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        let mut grads = GradStore::default();
        merge_parameters(&mut grads, initial, &self.parameters)?;
        let rope = RopeSlice {
            cos: &self.cos,
            sin: &self.sin,
            cos_half: None,
            sin_half: None,
        };
        for i in (0..self.model.layers.len()).rev() {
            let input = &self.boundaries[i];
            let (out, aux) =
                self.model.layers[i].forward(input, rope, None, self.mask.as_ref(), true)?;
            let mut seed = out.mul(&upstream)?.to_dtype(DType::F32)?.sum_all()?;
            if let Some(aux_grad) = &aux_gradients[i] {
                seed = (seed + aux.mul(aux_grad)?)?;
            }
            let mut local = seed.backward()?;
            upstream = take_gradient(&mut local, input)?;
            merge_parameters(&mut grads, local, &self.parameters)?;
        }
        if self.embedding.track_op() {
            let local = self
                .embedding
                .mul(&upstream)?
                .to_dtype(DType::F32)?
                .sum_all()?
                .backward()?;
            merge_parameters(&mut grads, local, &self.parameters)?;
        }
        Ok(grads)
    }
}
