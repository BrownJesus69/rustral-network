//! KV-cached autoregressive token generation backed by [`rustral_model::RustralModel`].

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};

use candle_core::{DType, Tensor};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rustral_model::RustralModel;

use crate::error::{Result, ServeError};
use crate::worker::{GenerationParams, StopReason, TokenSource};

/// Production [`TokenSource`] running KV-cached autoregressive decoding on a [`RustralModel`].
#[derive(Debug)]
pub struct ModelTokenSource {
    model: RustralModel,
}

impl ModelTokenSource {
    /// Wraps a loaded [`RustralModel`] as a [`TokenSource`].
    pub fn new(model: RustralModel) -> Self {
        Self { model }
    }

    /// Returns a reference to the underlying [`RustralModel`].
    pub fn model(&self) -> &RustralModel {
        &self.model
    }
}

impl TokenSource for ModelTokenSource {
    fn generate_tokens(
        &self,
        prompt_tokens: &[u32],
        params: &GenerationParams,
        cancelled: &AtomicBool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<StopReason> {
        if prompt_tokens.is_empty() {
            return Err(ServeError::InvalidRequest(
                "prompt encoded to zero tokens".to_owned(),
            ));
        }

        let cfg = self.model.config();
        for &tok in prompt_tokens {
            if (tok as usize) >= cfg.vocab_size {
                return Err(ServeError::InvalidRequest(format!(
                    "prompt token ID {tok} exceeds model vocab_size {}",
                    cfg.vocab_size
                )));
            }
        }

        let remaining_ctx = cfg
            .max_position_embeddings
            .saturating_sub(prompt_tokens.len());
        if remaining_ctx == 0 {
            return Err(ServeError::InvalidRequest(format!(
                "prompt length ({}) reaches or exceeds max_position_embeddings ({})",
                prompt_tokens.len(),
                cfg.max_position_embeddings
            )));
        }

        let max_steps = params.max_tokens.min(remaining_ctx);
        if max_steps == 0 {
            return Ok(StopReason::MaxTokens);
        }

        let device = self.model.device();
        let mut cache = self.model.new_kv_cache();
        let mut history: Vec<u32> = Vec::with_capacity(prompt_tokens.len() + max_steps);
        history.extend_from_slice(prompt_tokens);
        let mut rng = StdRng::seed_from_u64(params.seed);

        let mut step_input = Tensor::from_slice(prompt_tokens, (1, prompt_tokens.len()), device)?;

        for _ in 0..max_steps {
            if cancelled.load(Ordering::Acquire) {
                return Ok(StopReason::Cancelled);
            }

            let out = self.model.forward_with_logits_to_keep(
                &step_input,
                None,
                Some(&mut cache),
                false,
                1,
            )?;
            let mut logits = out
                .logits
                .squeeze(0)?
                .squeeze(0)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;

            let next_tok = select_next_token(&mut logits, &history, params, &mut rng)?;
            if next_tok == params.eos_token_id {
                return Ok(StopReason::Eos);
            }

            history.push(next_tok);
            if !on_token(next_tok) {
                return Ok(StopReason::Cancelled);
            }

            step_input = Tensor::from_slice(&[next_tok], (1, 1), device)?;
        }

        Ok(StopReason::MaxTokens)
    }
}

fn select_next_token(
    logits: &mut [f32],
    history: &[u32],
    params: &GenerationParams,
    rng: &mut StdRng,
) -> Result<u32> {
    if logits.is_empty() {
        return Err(ServeError::Internal(
            "model produced empty vocabulary logits".to_owned(),
        ));
    }

    if (params.repetition_penalty - 1.0).abs() > f64::EPSILON {
        let rp = params.repetition_penalty as f32;
        let seen: HashSet<u32> = history.iter().copied().collect();
        for tok in seen {
            if let Some(score) = logits.get_mut(tok as usize) {
                if *score > 0.0 {
                    *score /= rp;
                } else {
                    *score *= rp;
                }
            }
        }
    }

    if params.temperature <= 0.0 {
        return Ok(argmax(logits));
    }

    let inv_temp = 1.0 / (params.temperature as f32);
    for v in logits.iter_mut() {
        *v *= inv_temp;
    }

    if params.top_k > 0 && params.top_k < logits.len() {
        apply_top_k(logits, params.top_k);
    }

    if params.top_p < 1.0 {
        apply_top_p(logits, params.top_p);
    }

    sample_from_logits(logits, rng)
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx as u32
}

fn apply_top_k(logits: &mut [f32], k: usize) {
    let mut sorted = logits.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let threshold = sorted[k - 1];
    for v in logits.iter_mut() {
        if *v < threshold {
            *v = f32::NEG_INFINITY;
        }
    }
}

fn apply_top_p(logits: &mut [f32], top_p: f64) {
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));

    let max_val = indexed[0].1;
    if !max_val.is_finite() {
        return;
    }

    let mut exp_vals = Vec::with_capacity(indexed.len());
    let mut sum_exp = 0.0_f64;
    for &(_, val) in &indexed {
        let e = if val.is_finite() {
            ((val - max_val) as f64).exp()
        } else {
            0.0
        };
        exp_vals.push(e);
        sum_exp += e;
    }

    if sum_exp <= 0.0 {
        return;
    }

    let mut cum_prob = 0.0_f64;
    let mut cutoff_reached = false;
    for (rank, &(orig_idx, _)) in indexed.iter().enumerate() {
        if rank > 0 && cutoff_reached {
            logits[orig_idx] = f32::NEG_INFINITY;
        }
        cum_prob += exp_vals[rank] / sum_exp;
        if cum_prob > top_p {
            cutoff_reached = true;
        }
    }
}

fn sample_from_logits(logits: &[f32], rng: &mut StdRng) -> Result<u32> {
    let max_val = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, |acc, x| acc.max(x));
    if !max_val.is_finite() {
        return Err(ServeError::Internal(
            "all candidate logits are non-finite during sampling".to_owned(),
        ));
    }

    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0_f64;
    for &v in logits {
        let e = if v.is_finite() {
            ((v - max_val) as f64).exp()
        } else {
            0.0
        };
        probs.push(e);
        sum += e;
    }

    if !(sum.is_finite() && sum > 0.0) {
        return Ok(argmax(logits));
    }

    let target = rng.random::<f64>() * sum;
    let mut acc = 0.0_f64;
    let mut last_nonzero = 0usize;
    for (idx, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = idx;
            acc += p;
            if target < acc {
                return Ok(idx as u32);
            }
        }
    }
    Ok(last_nonzero as u32)
}
