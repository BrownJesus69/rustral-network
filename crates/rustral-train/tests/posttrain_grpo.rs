//! Tests for built-in rewards, GRPO/CISPO math, and end-to-end toy GRPO convergence.

use candle_core::{Device, Tensor, Var};
use rustral_data::PromptSample;
use rustral_model::RustralConfig;
use rustral_train::{
    build_reward_fn, compute_group_advantages, grpo_policy_loss, run_grpo, ArithmeticReward,
    DeviceSpec, FixedPromptBatchSource, GrpoLossType, GrpoTrainerConfig, JsonValidityReward,
    LengthPenaltyReward, RewardFn, ThinkFormatReward, TokenIdDecoder, TrainConfig, TrainDType,
    TrainHooks, TrainMode,
};
use tempfile::TempDir;

#[test]
fn builtin_rule_based_rewards_work_and_select_by_name() {
    let len_r = LengthPenaltyReward::default();
    assert_eq!(len_r.reward("", "too short"), -0.5);
    assert_eq!(
        len_r.reward("", "This completion is well within the valid length range."),
        0.5
    );

    let fmt_r = ThinkFormatReward;
    assert_eq!(fmt_r.reward("", "<think>step 1</think>final answer"), 1.0);
    assert_eq!(fmt_r.reward("", "no tags at all"), -0.5);

    let arith_r = ArithmeticReward;
    assert_eq!(
        arith_r.reward("What is 17 + 25?", "<think>17+25=42</think> 42"),
        1.0
    );
    assert_eq!(arith_r.reward("Compute 9 * 8", "The answer is 71"), 0.0);
    assert_eq!(arith_r.reward("Compute 100 - 37", "63"), 1.0);
    assert_eq!(arith_r.reward("What is 48 / 6?", "8"), 1.0);

    let json_r = JsonValidityReward;
    assert_eq!(json_r.reward("", r#"{"ok": true, "n": 3}"#), 1.0);
    assert_eq!(
        json_r.reward("", "<think>plan</think>\n```json\n[1, 2, 3]\n```"),
        1.0
    );
    assert_eq!(json_r.reward("", "{invalid json"), 0.0);

    let combo = build_reward_fn("format,json").unwrap();
    assert_eq!(combo.reward("", r#"<think>ok</think>{"a":1}"#), 2.0);
    assert!(build_reward_fn("nonexistent_reward").is_err());
}

#[test]
fn grpo_group_advantages_hand_computed_example() {
    let rewards = [1.0_f32, 0.0, 0.0, 1.0];
    let adv = compute_group_advantages(&rewards, 4).unwrap();
    // mean = 0.5, population std = 0.5, denom = 0.5 + 1e-4 = 0.5001
    // (r - mean) / (std + 1e-4) = [1, -1, -1, 1] * (0.5 / 0.5001)
    let expected_mag = 0.5_f32 / (0.5 + 1e-4);
    let expected = [expected_mag, -expected_mag, -expected_mag, expected_mag];
    for (got, exp) in adv.iter().zip(expected.iter()) {
        assert!((got - exp).abs() < 1e-5, "got={got}, expected={exp}");
    }
}

#[test]
fn grpo_and_cispo_clipped_objective_hand_computed_examples() {
    let dev = Device::Cpu;
    // Construct logp - old_logp = [0.0, ln(2.0), ln(0.5)] => ratio = [1.0, 2.0, 0.5].
    // Advantages = [1.0, 1.0, -1.0]; ref == pol so KL == 0 (set beta = 0.0 to isolate clip).
    let old_vals = vec![-1.0_f32, -1.0, -1.0];
    let pol_vals = vec![-1.0_f32, -1.0 + 2.0_f32.ln(), -1.0 + 0.5_f32.ln()];
    let adv = Tensor::new(&[1.0_f32, 1.0, -1.0], &dev).unwrap();
    let mask = Tensor::new(&[[1.0_f32], [1.0], [1.0]], &dev).unwrap();

    let pol_var =
        Var::from_tensor(&Tensor::from_vec(pol_vals.clone(), (3, 1), &dev).unwrap()).unwrap();
    let old = Tensor::from_vec(old_vals.clone(), (3, 1), &dev).unwrap();
    let ref_lp = Tensor::from_vec(pol_vals.clone(), (3, 1), &dev).unwrap();

    // GRPO with eps = 0.2:
    // row 0: ratio=1.0, adv=+1 -> min(1.0, 1.0) = 1.0
    // row 1: ratio=2.0, adv=+1 -> min(2.0, 1.2) = 1.2 (clipped! grad = 0)
    // row 2: ratio=0.5, adv=-1 -> min(-0.5, -0.8) = -0.8 (unclipped! wait: clipped=0.8*-1=-0.8 < -0.5, so clipped!)
    // mean loss = -(1.0 + 1.2 - 0.8) / 3 = -1.4 / 3
    let grpo_loss = grpo_policy_loss(
        pol_var.as_tensor(),
        &old,
        &ref_lp,
        &adv,
        &mask,
        GrpoLossType::Grpo,
        0.0,
        0.2,
        5.0,
    )
    .unwrap();
    let grpo_val: f32 = grpo_loss.to_scalar().unwrap();
    let expected_grpo = -1.4_f32 / 3.0;
    assert!(
        (grpo_val - expected_grpo).abs() < 1e-5,
        "expected {expected_grpo}, got {grpo_val}"
    );
    let grpo_grads = grpo_loss.backward().unwrap();
    let g_pol = grpo_grads
        .get(pol_var.as_tensor())
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    // Row 0 unclipped: d/dlogp = -adv * ratio / 3 = -1/3.
    assert!(
        (g_pol[0][0] - (-1.0 / 3.0)).abs() < 1e-5,
        "row0 grad={}",
        g_pol[0][0]
    );
    // Row 1 clipped (ratio 2.0 > 1.2, adv > 0): zero gradient.
    assert!(
        g_pol[1][0].abs() < 1e-5,
        "row1 grad should be 0, got {}",
        g_pol[1][0]
    );

    // CISPO with epsilon_high = 1.5:
    // clamped_ratio = [1.0, 1.5, 0.5] (detached), loss = -mean(clamped_ratio * adv * pol_logp).
    // Crucially, row 1 STILL receives non-zero gradient = -1.5 * 1.0 / 3 = -0.5!
    let cispo_var =
        Var::from_tensor(&Tensor::from_vec(pol_vals.clone(), (3, 1), &dev).unwrap()).unwrap();
    let cispo_loss = grpo_policy_loss(
        cispo_var.as_tensor(),
        &old,
        &ref_lp,
        &adv,
        &mask,
        GrpoLossType::Cispo,
        0.0,
        0.2,
        1.5,
    )
    .unwrap();
    let expected_cispo = -(1.0 * pol_vals[0] + 1.5 * pol_vals[1] - 0.5 * pol_vals[2]) / 3.0;
    let cispo_val: f32 = cispo_loss.to_scalar().unwrap();
    assert!(
        (cispo_val - expected_cispo).abs() < 1e-5,
        "expected {expected_cispo}, got {cispo_val}"
    );
    let cispo_grads = cispo_loss.backward().unwrap();
    let g_cispo = cispo_grads
        .get(cispo_var.as_tensor())
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    assert!(
        (g_cispo[1][0] - (-0.5)).abs() < 1e-5,
        "CISPO must keep gradient on clamped token: expected -0.5, got {}",
        g_cispo[1][0]
    );
}

struct TargetFirstTokenReward {
    target_id: u32,
}

impl RewardFn for TargetFirstTokenReward {
    fn reward(&self, _prompt: &str, completion: &str) -> f32 {
        match completion
            .split_whitespace()
            .next()
            .and_then(|s| s.parse::<u32>().ok())
        {
            Some(tok) if tok == self.target_id => 1.0,
            _ => 0.0,
        }
    }

    fn name(&self) -> &str {
        "target_first_token"
    }
}

#[test]
fn toy_vocab64_grpo_mean_reward_improves_from_under_03_to_over_06_within_150_steps() {
    let tmp = TempDir::new().unwrap();
    let mut model_cfg = RustralConfig::new(32, 1, false);
    model_cfg.vocab_size = 64;
    model_cfg.num_attention_heads = 4;
    model_cfg.num_key_value_heads = 2;
    model_cfg.head_dim = 8;
    model_cfg.intermediate_size = 64;
    model_cfg.max_position_embeddings = 32;

    let prompts = vec![
        PromptSample {
            prompt_text: "p0".to_string(),
            prompt_ids: vec![1, 5, 9],
        },
        PromptSample {
            prompt_text: "p1".to_string(),
            prompt_ids: vec![1, 6, 10],
        },
    ];
    let source = FixedPromptBatchSource::new(prompts, 2, 42, false, false).unwrap();

    let train_cfg = TrainConfig {
        mode: TrainMode::Grpo,
        preset: None,
        model_config: model_cfg,
        lora_config: None,
        out_dir: tmp.path().to_path_buf(),
        checkpoints_dir: None,
        run_name: "toy_grpo".to_string(),
        from_weight: None,
        resume: None,
        device: DeviceSpec::Cpu,
        dtype: TrainDType::F32,
        save_dtype: TrainDType::F32,
        epochs: 200,
        max_steps: Some(150),
        stop_after_steps: None,
        batch_size: 2,
        accum_steps: 1,
        lr: 1e-2,
        warmup_ratio: 0.0,
        weight_decay: 0.0,
        grad_clip: 1.0,
        max_consecutive_skips: 20,
        seed: 42,
        log_interval: 50,
        save_interval: 1000,
        max_seq_len: 8,
        enable_checkpointing: false,
    };

    let grpo_cfg = GrpoTrainerConfig {
        loss_type: GrpoLossType::Grpo,
        num_generations: 16,
        max_gen_len: 1,
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        beta: 0.01,
        epsilon: 0.2,
        epsilon_high: 5.0,
        chunk_size: 4,
        eos_token_id: None,
        pad_token_id: 0,
        ref_weight: None,
        seed: 42,
    };

    let mut hooks = TrainHooks::default();
    let (report, _state, rewards) = run_grpo(
        &train_cfg,
        grpo_cfg,
        Box::new(TokenIdDecoder),
        Box::new(TargetFirstTokenReward { target_id: 7 }),
        &source,
        &mut hooks,
    )
    .unwrap();

    assert_eq!(report.final_step, 150);
    assert_eq!(report.skipped_steps, 0);
    assert_eq!(rewards.len(), 150);

    let early_mean: f32 = rewards[..5].iter().sum::<f32>() / 5.0;
    let late_mean: f32 = rewards[140..150].iter().sum::<f32>() / 10.0;
    assert!(
        early_mean < 0.3,
        "expected initial mean reward < 0.3, got {early_mean:.4}"
    );
    assert!(
        late_mean > 0.6,
        "expected final mean reward > 0.6 within 150 steps, got {late_mean:.4}"
    );
}
