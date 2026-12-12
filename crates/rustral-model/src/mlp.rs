//! Dense SwiGLU feed-forward and sorted-dispatch Mixture-of-Experts (MoE) layers.

use candle_core::{DType, Tensor, D};
use candle_nn::ops::{silu, softmax, softmax_last_dim};
use candle_nn::{Linear, VarBuilder};

use crate::config::RustralConfig;
use crate::error::{ModelError, Result};
use crate::lora::LoraLinear;

/// SwiGLU feed-forward network: `down_proj(silu(gate_proj(x)) * up_proj(x))`.
#[derive(Debug, Clone)]
pub struct FeedForward {
    pub(crate) gate_proj: LoraLinear,
    pub(crate) up_proj: LoraLinear,
    pub(crate) down_proj: LoraLinear,
}

impl FeedForward {
    /// Loads a SwiGLU MLP with weights `gate_proj`, `up_proj`, and `down_proj` (no bias).
    pub fn load(hidden_size: usize, intermediate_size: usize, vb: VarBuilder) -> Result<Self> {
        let gate_proj =
            LoraLinear::load_no_bias(hidden_size, intermediate_size, vb.pp("gate_proj"))?;
        let up_proj = LoraLinear::load_no_bias(hidden_size, intermediate_size, vb.pp("up_proj"))?;
        let down_proj =
            LoraLinear::load_no_bias(intermediate_size, hidden_size, vb.pp("down_proj"))?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    pub(crate) fn visit_linears(
        &self,
        prefix: &str,
        f: &mut impl FnMut(String, &LoraLinear) -> Result<()>,
    ) -> Result<()> {
        f(format!("{prefix}.gate_proj"), &self.gate_proj)?;
        f(format!("{prefix}.up_proj"), &self.up_proj)?;
        f(format!("{prefix}.down_proj"), &self.down_proj)?;
        Ok(())
    }

    pub(crate) fn visit_linears_mut(
        &mut self,
        prefix: &str,
        f: &mut impl FnMut(String, &mut LoraLinear) -> Result<()>,
    ) -> Result<()> {
        f(format!("{prefix}.gate_proj"), &mut self.gate_proj)?;
        f(format!("{prefix}.up_proj"), &mut self.up_proj)?;
        f(format!("{prefix}.down_proj"), &mut self.down_proj)?;
        Ok(())
    }

    /// Applies the SwiGLU transformation to `x`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = silu(&self.gate_proj.forward(x)?)?;
        let up = self.up_proj.forward(x)?;
        self.down_proj.forward(&(gate * up)?)
    }
}

/// Sorted-dispatch Mixture-of-Experts feed-forward layer.
///
/// # Synchronization Guarantee (fixes upstream #835)
///
/// Unlike the naive per-expert `.any()`/`.nonzero()` loop (which performs `~3 * num_experts`
/// device-to-host syncs per layer), this implementation performs **at most 1 device-to-host sync
/// per MoE layer**:
/// 1. Flatten all `(token, slot)` routing assignments and run one `arg_sort_last_dim` by expert ID.
/// 2. Accumulate per-expert token counts on-device via `index_add` and perform a single `to_vec1`
///    read of the `[num_experts]` count vector.
/// 3. For each active expert (`count > 0`), `narrow` its contiguous sorted segment, run the expert
///    on `index_select`ed tokens, scale by routing weights, and `index_add` back into the output.
///
/// # Top-1 Router Gradients (fixes upstream #858)
///
/// When `num_experts_per_tok == 1` and `norm_topk_prob == true`, the routing weight uses a
/// straight-through estimator `top1 - top1.detach() + 1.0`: its forward value is identically `1.0`,
/// while gradients flow cleanly back into `gate.weight`.
#[derive(Debug, Clone)]
pub struct MoeFeedForward {
    pub(crate) gate: LoraLinear,
    pub(crate) experts: Vec<FeedForward>,
    pub(crate) num_experts: usize,
    pub(crate) num_experts_per_tok: usize,
    pub(crate) norm_topk_prob: bool,
    pub(crate) router_aux_loss_coef: f64,
}

impl MoeFeedForward {
    /// Loads an MoE layer with router `gate` and experts `experts.0..num_experts`.
    pub fn load(config: &RustralConfig, vb: VarBuilder) -> Result<Self> {
        let gate = LoraLinear::load_no_bias(config.hidden_size, config.num_experts, vb.pp("gate"))?;
        let mut experts = Vec::with_capacity(config.num_experts);
        let experts_vb = vb.pp("experts");
        for i in 0..config.num_experts {
            experts.push(FeedForward::load(
                config.hidden_size,
                config.moe_intermediate_size,
                experts_vb.pp(i),
            )?);
        }
        Ok(Self {
            gate,
            experts,
            num_experts: config.num_experts,
            num_experts_per_tok: config.num_experts_per_tok,
            norm_topk_prob: config.norm_topk_prob,
            router_aux_loss_coef: config.router_aux_loss_coef,
        })
    }

    /// Returns a reference to the router linear projection.
    pub fn gate(&self) -> &Linear {
        self.gate.base()
    }

    pub(crate) fn visit_linears(
        &self,
        prefix: &str,
        f: &mut impl FnMut(String, &LoraLinear) -> Result<()>,
    ) -> Result<()> {
        f(format!("{prefix}.gate"), &self.gate)?;
        for (i, expert) in self.experts.iter().enumerate() {
            expert.visit_linears(&format!("{prefix}.experts.{i}"), f)?;
        }
        Ok(())
    }

    pub(crate) fn visit_linears_mut(
        &mut self,
        prefix: &str,
        f: &mut impl FnMut(String, &mut LoraLinear) -> Result<()>,
    ) -> Result<()> {
        f(format!("{prefix}.gate"), &mut self.gate)?;
        for (i, expert) in self.experts.iter_mut().enumerate() {
            expert.visit_linears_mut(&format!("{prefix}.experts.{i}"), f)?;
        }
        Ok(())
    }

    /// Returns a slice of the routed expert feed-forward networks.
    pub fn experts(&self) -> &[FeedForward] {
        &self.experts
    }

    /// Runs sorted-dispatch MoE forward and returns `(output, aux_loss)`.
    ///
    /// `aux_loss` is a scalar `F32` tensor computed only when `train && router_aux_loss_coef > 0`,
    /// and scalar `0.0` otherwise.
    pub fn forward(&self, x: &Tensor, train: bool) -> Result<(Tensor, Tensor)> {
        let (bsz, seq_len, hidden_dim) = x.dims3()?;
        let n_tokens = bsz * seq_len;
        let device = x.device();
        if n_tokens == 0 {
            return Err(ModelError::InvalidShape {
                expected: "non-empty [B, T, H] tensor".to_string(),
                actual: format!("[{bsz}, {seq_len}, {hidden_dim}]"),
            });
        }

        let k = self.num_experts_per_tok;
        let n_pairs = n_tokens * k;
        let x_flat = x.reshape((n_tokens, hidden_dim))?;

        let router_logits = self.gate.forward(&x_flat)?;
        let scores = if !router_logits.track_op() {
            softmax_last_dim(&router_logits.contiguous()?)?
        } else {
            softmax(&router_logits, D::Minus1)?
        };

        // Top-k routing indices and probabilities via descending sort along the expert axis.
        let sorted_expert_order = scores.arg_sort_last_dim(false)?;
        let topk_idx = sorted_expert_order.narrow(1, 0, k)?.contiguous()?;
        let mut topk_weight = scores.gather(&topk_idx, 1)?;

        if self.norm_topk_prob {
            if k > 1 {
                let denom = (topk_weight.sum_keepdim(D::Minus1)? + 1e-20)?;
                topk_weight = topk_weight.broadcast_div(&denom)?;
            } else {
                // Straight-through weight: forward == 1.0, gradient flows into `gate.weight`.
                let detached_scores = softmax(&self.gate.forward(&x_flat.detach())?, D::Minus1)?;
                let top1 = detached_scores.gather(&topk_idx, 1)?;
                topk_weight = ((&top1 - &top1.detach())? + 1.0)?;
            }
        }

        // Flatten (token, slot) pairs and perform a single arg_sort by expert ID.
        let topk_idx_flat = topk_idx.reshape(n_pairs)?;
        let topk_weight_flat = topk_weight.reshape((n_pairs, 1))?;
        let dispatch_order = topk_idx_flat.arg_sort_last_dim(true)?;

        let mut token_ids = Vec::with_capacity(n_pairs);
        for tok in 0..n_tokens {
            let tok_u32 = tok as u32;
            for _ in 0..k {
                token_ids.push(tok_u32);
            }
        }
        let token_ids_tensor = Tensor::from_vec(token_ids, n_pairs, device)?;
        let sorted_tokens = token_ids_tensor.index_select(&dispatch_order, 0)?;
        let sorted_weights = topk_weight_flat.index_select(&dispatch_order, 0)?;

        // Compute per-expert assignment counts on-device, then perform ONE host read.
        let ones = Tensor::ones(n_pairs, DType::F32, device)?;
        let counts_tensor = Tensor::zeros(self.num_experts, DType::F32, device)?.index_add(
            &topk_idx_flat,
            &ones,
            0,
        )?;
        let counts_host: Vec<f32> = counts_tensor.to_vec1()?;

        let mut y = Tensor::zeros((n_tokens, hidden_dim), x_flat.dtype(), device)?;
        let mut offset = 0usize;
        for (expert_idx, expert) in self.experts.iter().enumerate() {
            let count = counts_host[expert_idx].round() as usize;
            if count == 0 {
                continue;
            }
            let seg_tokens = sorted_tokens.narrow(0, offset, count)?;
            let seg_weights = sorted_weights.narrow(0, offset, count)?;
            let expert_in = x_flat.index_select(&seg_tokens, 0)?;
            let expert_out = expert.forward(&expert_in)?;
            let weighted = expert_out
                .broadcast_mul(&seg_weights.to_dtype(expert_out.dtype())?)?
                .to_dtype(y.dtype())?;
            y = y.index_add(&seg_tokens, &weighted, 0)?;
            offset += count;
        }

        // Reference aux loss:
        //   load_k_e = one_hot(topk_idx, E).float().mean(0)  -> [k, E]
        //   aux = (load_k_e * scores.mean(0)).sum() * E * coef
        // Summing load_k_e across slots gives counts_tensor / n_tokens of shape [E].
        let aux_loss = if train && self.router_aux_loss_coef > 0.0 {
            let load = (counts_tensor / (n_tokens as f64))?;
            let mean_scores = scores.to_dtype(DType::F32)?.mean(0)?;
            let dot = (load * mean_scores)?.sum_all()?;
            (dot * (self.num_experts as f64 * self.router_aux_loss_coef))?
        } else {
            Tensor::zeros((), DType::F32, device)?
        };

        Ok((y.reshape((bsz, seq_len, hidden_dim))?, aux_loss))
    }
}

/// Polymorphic MLP block used inside each transformer layer.
#[derive(Debug, Clone)]
pub enum Mlp {
    /// Dense SwiGLU feed-forward layer.
    Dense(FeedForward),
    /// Routed Mixture-of-Experts feed-forward layer.
    Moe(MoeFeedForward),
}

impl Mlp {
    /// Loads either a dense or MoE MLP according to `config.use_moe`.
    pub fn load(config: &RustralConfig, vb: VarBuilder) -> Result<Self> {
        if config.use_moe {
            Ok(Self::Moe(MoeFeedForward::load(config, vb)?))
        } else {
            Ok(Self::Dense(FeedForward::load(
                config.hidden_size,
                config.intermediate_size,
                vb,
            )?))
        }
    }

    /// Runs the MLP and returns `(hidden, aux_loss)`. Dense layers return scalar `0.0` aux loss.
    pub fn forward(&self, x: &Tensor, train: bool) -> Result<(Tensor, Tensor)> {
        match self {
            Self::Dense(ff) => Ok((ff.forward(x)?, Tensor::zeros((), DType::F32, x.device())?)),
            Self::Moe(moe) => moe.forward(x, train),
        }
    }

    pub(crate) fn visit_linears(
        &self,
        prefix: &str,
        f: &mut impl FnMut(String, &LoraLinear) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Dense(ff) => ff.visit_linears(prefix, f),
            Self::Moe(moe) => moe.visit_linears(prefix, f),
        }
    }

    pub(crate) fn visit_linears_mut(
        &mut self,
        prefix: &str,
        f: &mut impl FnMut(String, &mut LoraLinear) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Dense(ff) => ff.visit_linears_mut(prefix, f),
            Self::Moe(moe) => moe.visit_linears_mut(prefix, f),
        }
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Module, Tensor};
    use candle_nn::{ops::softmax, VarBuilder, VarMap};

    use super::*;

    /// Naive per-expert loop reference implementation for MoE parity unit testing.
    fn naive_moe_reference(
        moe: &MoeFeedForward,
        x: &Tensor,
        num_experts_per_tok: usize,
        norm_topk_prob: bool,
    ) -> Tensor {
        let (bsz, seq_len, hidden_dim) = x.dims3().unwrap();
        let n_tokens = bsz * seq_len;
        let x_flat = x.reshape((n_tokens, hidden_dim)).unwrap();
        let scores = softmax(&moe.gate().forward(&x_flat).unwrap(), D::Minus1).unwrap();
        let scores_vec = scores.to_vec2::<f32>().unwrap();

        let mut out_rows = vec![vec![0.0_f32; hidden_dim]; n_tokens];
        for (tok, row) in scores_vec.iter().enumerate() {
            let mut ranked: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            let topk = &ranked[..num_experts_per_tok];
            let weight_sum: f32 = topk.iter().map(|(_, w)| *w).sum();

            let tok_x = x_flat.narrow(0, tok, 1).unwrap();
            for &(expert_idx, raw_w) in topk {
                let w = if norm_topk_prob {
                    if num_experts_per_tok > 1 {
                        raw_w / (weight_sum + 1e-20)
                    } else {
                        1.0
                    }
                } else {
                    raw_w
                };
                let expert_out = moe.experts()[expert_idx]
                    .forward(&tok_x)
                    .unwrap()
                    .squeeze(0)
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                for (dst, &src) in out_rows[tok].iter_mut().zip(expert_out.iter()) {
                    *dst += src * w;
                }
            }
        }

        let flat: Vec<f32> = out_rows.into_iter().flatten().collect();
        Tensor::from_vec(flat, (bsz, seq_len, hidden_dim), x.device()).unwrap()
    }

    #[test]
    fn sorted_dispatch_matches_naive_reference() {
        let device = Device::Cpu;
        for k in [1usize, 2usize] {
            let mut cfg = RustralConfig::new(32, 1, true);
            cfg.num_attention_heads = 4;
            cfg.num_key_value_heads = 2;
            cfg.head_dim = 8;
            cfg.intermediate_size = 64;
            cfg.moe_intermediate_size = 64;
            cfg.num_experts = 4;
            cfg.num_experts_per_tok = k;
            cfg.norm_topk_prob = true;

            let varmap = VarMap::new();
            let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
            let moe = MoeFeedForward::load(&cfg, vb).unwrap();

            let x = Tensor::randn(0.0_f32, 1.0_f32, (2, 7, 32), &device).unwrap();
            let (actual, _aux) = moe.forward(&x, true).unwrap();
            let expected = naive_moe_reference(&moe, &x, k, cfg.norm_topk_prob);

            let max_diff: f32 = (&actual - &expected)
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
                max_diff < 1e-5,
                "MoE sorted dispatch vs naive reference max diff {max_diff} >= 1e-5 (k={k})"
            );
        }
    }
}
