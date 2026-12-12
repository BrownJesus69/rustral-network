//! Autoregressive token generation with KV caching, greedy decoding, and top-k/top-p sampling.

use std::collections::HashSet;

use candle_core::{DType, Tensor};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::error::{ModelError, Result};
use crate::model::RustralModel;

/// Sampling and stopping parameters for [`generate`].
#[derive(Debug, Clone, PartialEq)]
pub struct GenerationConfig {
    /// Maximum number of new tokens to generate per sequence.
    pub max_new_tokens: usize,
    /// Softmax temperature applied when `do_sample` is `true` (must be finite and `> 0.0`).
    pub temperature: f64,
    /// If `> 0`, restrict sampling to the top `top_k` tokens.
    pub top_k: usize,
    /// Nucleus sampling cumulative probability threshold in `(0.0, 1.0]`.
    pub top_p: f64,
    /// Repetition penalty applied to previously seen token IDs (`1.0` disables).
    pub repetition_penalty: f64,
    /// When `false`, selects the argmax token deterministically; when `true`, samples with `seed`.
    pub do_sample: bool,
    /// Optional end-of-sequence token ID for per-sequence early stopping (finished rows pad with EOS).
    pub eos_token_id: Option<u32>,
    /// RNG seed for deterministic sampling when `do_sample` is `true`.
    pub seed: u64,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            temperature: 0.85,
            top_k: 50,
            top_p: 0.85,
            repetition_penalty: 1.0,
            do_sample: true,
            eos_token_id: Some(2),
            seed: 42,
        }
    }
}

impl GenerationConfig {
    fn validate(&self) -> Result<()> {
        if self.do_sample && !(self.temperature.is_finite() && self.temperature > 0.0) {
            return Err(ModelError::InvalidConfig(format!(
                "sampling temperature ({}) must be finite and positive",
                self.temperature
            )));
        }
        if !(self.top_p.is_finite() && self.top_p > 0.0 && self.top_p <= 1.0) {
            return Err(ModelError::InvalidConfig(format!(
                "top_p ({}) must be in (0.0, 1.0]",
                self.top_p
            )));
        }
        if !(self.repetition_penalty.is_finite() && self.repetition_penalty > 0.0) {
            return Err(ModelError::InvalidConfig(format!(
                "repetition_penalty ({}) must be finite and positive",
                self.repetition_penalty
            )));
        }
        Ok(())
    }
}

/// Autoregressively generates up to `cfg.max_new_tokens` tokens using the model's KV cache.
///
/// Returns one `Vec<u32>` per batch item containing the prompt tokens followed by the generated
/// tokens. When `cfg.eos_token_id` is `Some(eos)`, finished sequences are padded with `eos` until
/// every sequence in the batch has finished (or `max_new_tokens` is reached).
pub fn generate(
    model: &RustralModel,
    input_ids: &Tensor,
    cfg: &GenerationConfig,
) -> Result<Vec<Vec<u32>>> {
    cfg.validate()?;
    let (bsz, prompt_len) = input_ids.dims2()?;
    if bsz == 0 || prompt_len == 0 {
        return Err(ModelError::InvalidInput(format!(
            "input_ids must be non-empty 2D tensor, got [{bsz}, {prompt_len}]"
        )));
    }

    let prompt_i64 = input_ids.to_dtype(DType::I64)?.to_vec2::<i64>()?;
    let mut sequences: Vec<Vec<u32>> = Vec::with_capacity(bsz);
    for row in prompt_i64 {
        let mut seq = Vec::with_capacity(prompt_len + cfg.max_new_tokens);
        for tok in row {
            if tok < 0 || (tok as usize) >= model.config().vocab_size {
                return Err(ModelError::InvalidInput(format!(
                    "prompt token ID {tok} out of range for vocab_size {}",
                    model.config().vocab_size
                )));
            }
            seq.push(tok as u32);
        }
        sequences.push(seq);
    }

    if cfg.max_new_tokens == 0 {
        return Ok(sequences);
    }

    let device = model.device();
    let mut cache = model.new_kv_cache();
    let mut finished = vec![false; bsz];
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let mut step_input = input_ids.to_device(device)?;

    for _ in 0..cfg.max_new_tokens {
        let out =
            model.forward_with_logits_to_keep(&step_input, None, Some(&mut cache), false, 1)?;
        let last_logits = out
            .logits
            .squeeze(1)?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;

        let mut next_tokens = Vec::with_capacity(bsz);
        for (b, mut row_logits) in last_logits.into_iter().enumerate() {
            let next_tok = if finished[b] {
                cfg.eos_token_id.unwrap_or(0)
            } else {
                select_next_token(&mut row_logits, &sequences[b], cfg, &mut rng)?
            };
            sequences[b].push(next_tok);
            next_tokens.push(next_tok);
            if let Some(eos) = cfg.eos_token_id {
                if next_tok == eos {
                    finished[b] = true;
                }
            }
        }

        if cfg.eos_token_id.is_some() && finished.iter().all(|&f| f) {
            break;
        }

        step_input = Tensor::from_vec(next_tokens, (bsz, 1), device)?;
    }

    Ok(sequences)
}

fn select_next_token(
    logits: &mut [f32],
    history: &[u32],
    cfg: &GenerationConfig,
    rng: &mut StdRng,
) -> Result<u32> {
    if logits.is_empty() {
        return Err(ModelError::InvalidInput(
            "empty logits slice during generation".to_string(),
        ));
    }

    if cfg.do_sample {
        let inv_temp = 1.0 / (cfg.temperature as f32);
        for v in logits.iter_mut() {
            *v *= inv_temp;
        }
    }

    if (cfg.repetition_penalty - 1.0).abs() > f64::EPSILON {
        let rp = cfg.repetition_penalty as f32;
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

    if !cfg.do_sample {
        return Ok(argmax(logits));
    }

    if cfg.top_k > 0 && cfg.top_k < logits.len() {
        apply_top_k(logits, cfg.top_k);
    }

    if cfg.top_p < 1.0 {
        apply_top_p(logits, cfg.top_p);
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
    let mut sorted: Vec<f32> = logits.to_vec();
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

    let mut exp_vals: Vec<f64> = Vec::with_capacity(indexed.len());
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
        return Err(ModelError::InvalidInput(
            "all candidate logits are non-finite during sampling".to_string(),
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

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Tensor};
    use candle_nn::{VarBuilder, VarMap};

    use super::*;
    use crate::config::RustralConfig;

    #[test]
    fn seeded_sampling_is_deterministic_and_eos_pads_finished_rows() {
        let device = Device::Cpu;
        let mut cfg = RustralConfig::new(32, 1, false);
        cfg.vocab_size = 32;
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 8;
        cfg.intermediate_size = 64;
        cfg.max_position_embeddings = 64;

        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let model = RustralModel::new(&cfg, vb).unwrap();
        let prompt = Tensor::new(&[[1_i64, 4, 7], [2, 5, 8]], &device).unwrap();

        let gen_cfg = GenerationConfig {
            max_new_tokens: 6,
            temperature: 0.9,
            top_k: 8,
            top_p: 0.9,
            repetition_penalty: 1.15,
            do_sample: true,
            eos_token_id: None,
            seed: 12345,
        };
        let run1 = generate(&model, &prompt, &gen_cfg).unwrap();
        let run2 = generate(&model, &prompt, &gen_cfg).unwrap();
        assert_eq!(run1, run2);
        assert_eq!(run1[0].len(), 9);
        assert_eq!(run1[1].len(), 9);

        // Pick a token that row 0 produces at step 0 as EOS and verify row 0 pads with EOS.
        let greedy = generate(
            &model,
            &prompt,
            &GenerationConfig {
                max_new_tokens: 4,
                do_sample: false,
                eos_token_id: None,
                ..GenerationConfig::default()
            },
        )
        .unwrap();
        let eos_tok = greedy[0][3];
        let with_eos = generate(
            &model,
            &prompt,
            &GenerationConfig {
                max_new_tokens: 4,
                do_sample: false,
                eos_token_id: Some(eos_tok),
                ..GenerationConfig::default()
            },
        )
        .unwrap();
        assert!(with_eos[0][3..].iter().all(|&t| t == eos_tok));
    }
}
