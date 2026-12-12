//! GRPO and CISPO RL post-training through the shared [`TrainLoop`] (fixes upstream #853).

use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};
use candle_nn::VarMap;
use rustral_data::TrainBatch;
use rustral_model::{generate, GenerationConfig, RustralConfig, RustralModel};

use crate::batch_source::TrainBatchSource;
use crate::config::{StepLoss, StepObjective, TrainConfig, TrainHooks, TrainReport, TrainState};
use crate::error::{Result, TrainError};
use crate::init::build_frozen_model;
use crate::logprob::token_logprobs;
use crate::reward::RewardFn;
use crate::trainer::TrainLoop;

pub use crate::config::{GrpoLossType, GrpoTrainerConfig};
pub use crate::posttrain_source::{
    FixedPromptBatchSource, PromptBatchSource, TokenDecoder, TokenIdDecoder,
};

/// Computes group-normalized advantages `(r - mean) / (std + 1e-4)` using population std
/// (`unbiased = false`), matching `train_grpo.py`.
pub fn compute_group_advantages(rewards: &[f32], num_generations: usize) -> Result<Vec<f32>> {
    if num_generations == 0 || rewards.is_empty() || rewards.len() % num_generations != 0 {
        return Err(TrainError::InvalidConfig(format!(
            "rewards length ({}) must be a positive multiple of num_generations ({num_generations})",
            rewards.len()
        )));
    }
    let mut advantages = Vec::with_capacity(rewards.len());
    for group in rewards.chunks_exact(num_generations) {
        let g = num_generations as f64;
        let mean = group.iter().map(|&r| f64::from(r)).sum::<f64>() / g;
        let var = group
            .iter()
            .map(|&r| {
                let d = f64::from(r) - mean;
                d * d
            })
            .sum::<f64>()
            / g;
        let std = var.sqrt();
        let denom = std + 1e-4;
        for &r in group {
            advantages.push(((f64::from(r) - mean) / denom) as f32);
        }
    }
    Ok(advantages)
}

/// Computes the non-negative k3 KL divergence estimator `exp(ref - pol) - (ref - pol) - 1`.
pub fn k3_kl_penalty(ref_logps: &Tensor, policy_logps: &Tensor) -> Result<Tensor> {
    let kl_div = (ref_logps.to_dtype(DType::F32)?.detach() - policy_logps.to_dtype(DType::F32)?)?;
    Ok(((kl_div.exp()? - &kl_div)? - 1.0)?)
}

/// Computes the masked GRPO or CISPO scalar policy loss over completion tokens `[N, R]`.
#[allow(clippy::too_many_arguments)]
pub fn grpo_policy_loss(
    policy_logps: &Tensor,
    old_logps: &Tensor,
    ref_logps: &Tensor,
    advantages: &Tensor,
    completion_mask: &Tensor,
    loss_type: GrpoLossType,
    beta: f64,
    epsilon: f64,
    epsilon_high: f64,
) -> Result<Tensor> {
    let pol = policy_logps.to_dtype(DType::F32)?;
    let old = old_logps.to_dtype(DType::F32)?.detach();
    let mask = completion_mask.to_dtype(DType::F32)?;
    let adv = advantages.to_dtype(DType::F32)?.unsqueeze(1)?;

    let per_token_kl = k3_kl_penalty(ref_logps, &pol)?;
    let ratio = (&pol - &old)?.exp()?;

    let per_token_loss = match loss_type {
        GrpoLossType::Cispo => {
            let clamped = ratio.clamp(0.0_f64, epsilon_high)?.detach();
            let pg = clamped.broadcast_mul(&adv)?.mul(&pol)?;
            let kl_term = (&per_token_kl * beta)?;
            (pg - kl_term)?.neg()?
        }
        GrpoLossType::Grpo => {
            let clipped = ratio.clamp(1.0 - epsilon, 1.0 + epsilon)?;
            let surr1 = ratio.broadcast_mul(&adv)?;
            let surr2 = clipped.broadcast_mul(&adv)?;
            let surr = surr1.minimum(&surr2)?;
            let kl_term = (&per_token_kl * beta)?;
            (surr - kl_term)?.neg()?
        }
    };

    let row_sum = (per_token_loss * &mask)?.sum(1)?;
    let row_denom = mask.sum(1)?.clamp(1.0_f64, f64::from(f32::MAX))?;
    Ok((row_sum / row_denom)?.mean_all()?)
}

/// [`StepObjective`] executing seeded rollouts, rule-based/custom reward scoring, group-normalized
/// advantages, k3 KL penalty, and GRPO/CISPO loss inside [`TrainLoop`].
pub struct GrpoObjective {
    cfg: GrpoTrainerConfig,
    model_cfg: RustralConfig,
    default_from_weight: Option<PathBuf>,
    decoder: Box<dyn TokenDecoder>,
    reward_fn: Box<dyn RewardFn>,
    ref_model: Option<RustralModel>,
    /// Mean rollout reward per micro-batch recorded during training.
    pub reward_history: Vec<f32>,
}

impl GrpoObjective {
    /// Creates a new [`GrpoObjective`].
    pub fn new(
        train_config: &TrainConfig,
        grpo_cfg: GrpoTrainerConfig,
        decoder: Box<dyn TokenDecoder>,
        reward_fn: Box<dyn RewardFn>,
    ) -> Result<Self> {
        grpo_cfg.validate()?;
        Ok(Self {
            cfg: grpo_cfg,
            model_cfg: train_config.model_config.clone(),
            default_from_weight: train_config.from_weight.clone(),
            decoder,
            reward_fn,
            ref_model: None,
            reward_history: Vec::new(),
        })
    }
}

impl StepObjective for GrpoObjective {
    fn on_init(
        &mut self,
        _model: &RustralModel,
        varmap: &VarMap,
        dtype: DType,
        device: &Device,
    ) -> Result<()> {
        let weight_path = self
            .cfg
            .ref_weight
            .as_deref()
            .or(self.default_from_weight.as_deref());
        let ref_model = build_frozen_model(
            &self.model_cfg,
            weight_path,
            Some(varmap),
            self.cfg.seed,
            dtype,
            device,
        )?;
        self.ref_model = Some(ref_model);
        Ok(())
    }

    fn compute_loss(
        &mut self,
        model: &RustralModel,
        batch: &TrainBatch,
        device: &Device,
        next_step: usize,
    ) -> Result<StepLoss> {
        let TrainBatch::Prompts(prompt_batch) = batch else {
            return Err(TrainError::InvalidConfig(
                "GrpoObjective requires TrainBatch::Prompts".to_string(),
            ));
        };
        let ref_model = self.ref_model.as_ref().ok_or_else(|| {
            TrainError::InvalidConfig("GrpoObjective::on_init was not called".to_string())
        })?;
        if prompt_batch.prompts.is_empty() {
            return Err(TrainError::InvalidConfig("empty prompt batch".to_string()));
        }

        let g = self.cfg.num_generations;
        let mut all_seqs: Vec<Vec<u32>> = Vec::with_capacity(prompt_batch.prompts.len() * g);
        let mut prompt_lens: Vec<usize> = Vec::with_capacity(prompt_batch.prompts.len() * g);
        let mut active_comp_lens: Vec<usize> = Vec::with_capacity(prompt_batch.prompts.len() * g);
        let mut rewards: Vec<f32> = Vec::with_capacity(prompt_batch.prompts.len() * g);

        for (p_idx, sample) in prompt_batch.prompts.iter().enumerate() {
            if sample.prompt_ids.is_empty() {
                return Err(TrainError::InvalidConfig(
                    "prompt_ids must be non-empty".to_string(),
                ));
            }
            let p_len = sample.prompt_ids.len();
            let mut repeated = Vec::with_capacity(g * p_len);
            for _ in 0..g {
                repeated.extend(sample.prompt_ids.iter().map(|&id| i64::from(id)));
            }
            let prompt_tensor = Tensor::from_vec(repeated, (g, p_len), device)?;
            let gen_cfg = GenerationConfig {
                max_new_tokens: self.cfg.max_gen_len,
                temperature: self.cfg.temperature,
                top_k: self.cfg.top_k,
                top_p: self.cfg.top_p,
                repetition_penalty: 1.0,
                do_sample: true,
                eos_token_id: self.cfg.eos_token_id,
                seed: mix_rollout_seed(self.cfg.seed, next_step as u64, p_idx as u64),
            };
            let generated = generate(model, &prompt_tensor, &gen_cfg)?;
            for seq in generated {
                let comp = &seq[p_len..];
                let active_len = match self.cfg.eos_token_id {
                    Some(eos) => comp
                        .iter()
                        .position(|&t| t == eos)
                        .map_or(comp.len(), |idx| idx + 1),
                    None => comp.len(),
                };
                let text = self.decoder.decode(&comp[..active_len])?;
                let r = self.reward_fn.reward(&sample.prompt_text, &text);
                rewards.push(r);
                prompt_lens.push(p_len);
                active_comp_lens.push(active_len);
                all_seqs.push(seq);
            }
        }

        let mean_reward = rewards.iter().sum::<f32>() / (rewards.len() as f32);
        self.reward_history.push(mean_reward);
        let advantages = compute_group_advantages(&rewards, g)?;

        let n_rows = all_seqs.len();
        let max_len = all_seqs.iter().map(Vec::len).max().unwrap_or(2).max(2);
        let min_prompt = prompt_lens.iter().copied().min().unwrap_or(1).max(1);
        let start = min_prompt - 1;
        let span = max_len - 1 - start;

        let mut flat_ids = Vec::with_capacity(n_rows * max_len);
        let mut flat_attn = Vec::with_capacity(n_rows * max_len);
        let mut flat_cmask = Vec::with_capacity(n_rows * span);

        for (row_idx, seq) in all_seqs.iter().enumerate() {
            let p_len = prompt_lens[row_idx];
            let active_comp = active_comp_lens[row_idx];
            let valid_total = p_len + active_comp;
            for pos in 0..max_len {
                if pos < seq.len() {
                    flat_ids.push(i64::from(seq[pos]));
                } else {
                    flat_ids.push(i64::from(self.cfg.pad_token_id));
                }
                flat_attn.push(if pos < valid_total { 1.0_f32 } else { 0.0_f32 });
            }
            let comp_start = p_len - 1;
            let comp_end = comp_start + active_comp;
            for offset in 0..span {
                let pred_pos = start + offset;
                let active = pred_pos >= comp_start && pred_pos < comp_end;
                flat_cmask.push(if active { 1.0_f32 } else { 0.0_f32 });
            }
        }

        let output_ids = Tensor::from_vec(flat_ids, (n_rows, max_len), device)?;
        let attn_mask = Tensor::from_vec(flat_attn, (n_rows, max_len), device)?;
        let comp_mask = Tensor::from_vec(flat_cmask, (n_rows, span), device)?;
        let adv_tensor = Tensor::from_vec(advantages, n_rows, device)?;
        let labels_comp = output_ids.narrow(1, start + 1, span)?;

        let out = model.forward_hidden(&output_ids, Some(&attn_mask), None, true)?;
        let hidden_comp = out.hidden.narrow(1, start, span)?;
        let policy_logps = token_logprobs(
            &hidden_comp,
            Some(model.lm_head()),
            &labels_comp,
            self.cfg.chunk_size,
        )?;
        let old_logps = policy_logps.detach();

        let ref_hidden = ref_model
            .forward_hidden(&output_ids, Some(&attn_mask), None, false)?
            .hidden
            .narrow(1, start, span)?
            .detach();
        let ref_logps = token_logprobs(
            &ref_hidden,
            Some(ref_model.lm_head()),
            &labels_comp,
            self.cfg.chunk_size,
        )?
        .detach();

        let policy_loss = grpo_policy_loss(
            &policy_logps,
            &old_logps,
            &ref_logps,
            &adv_tensor,
            &comp_mask,
            self.cfg.loss_type,
            self.cfg.beta,
            self.cfg.epsilon,
            self.cfg.epsilon_high,
        )?;
        let aux_val = out.aux_loss.to_dtype(DType::F32)?.to_scalar::<f32>()?;
        let total = (policy_loss + &out.aux_loss)?;

        Ok(StepLoss {
            loss: total,
            aux_loss: aux_val,
            num_tokens: n_rows * span,
            metrics: vec![("reward", mean_reward)],
        })
    }
}

/// Runs GRPO or CISPO training through the shared [`TrainLoop`], returning
/// `(report, state, reward_history)`.
pub fn run_grpo(
    train_config: &TrainConfig,
    grpo_config: GrpoTrainerConfig,
    decoder: Box<dyn TokenDecoder>,
    reward_fn: Box<dyn RewardFn>,
    source: &dyn TrainBatchSource,
    hooks: &mut TrainHooks,
) -> Result<(TrainReport, TrainState, Vec<f32>)> {
    let mut objective = GrpoObjective::new(train_config, grpo_config, decoder, reward_fn)?;
    let (report, state) = TrainLoop::run_objective(train_config, source, &mut objective, hooks)?;
    Ok((report, state, objective.reward_history))
}

fn mix_rollout_seed(base: u64, step: u64, prompt_idx: u64) -> u64 {
    let mut z = base
        .wrapping_add(step.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(prompt_idx.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
