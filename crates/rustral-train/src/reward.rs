//! Extensible [`RewardFn`] trait and built-in deterministic rule-based rewards for GRPO/CISPO.

use crate::error::{Result, TrainError};

/// Extensible reward function interface for RL post-training rollouts.
///
/// Built-in implementations cover length penalties, `<think>..</think>` formatting, exact-match
/// arithmetic checking, and JSON validity. Downstream crates may implement this trait for custom
/// verifiers or neural reward models.
pub trait RewardFn: Send + Sync {
    /// Computes a scalar reward for `completion` given `prompt`.
    fn reward(&self, prompt: &str, completion: &str) -> f32;

    /// Human-readable reward identifier used in logs.
    fn name(&self) -> &str {
        "custom"
    }

    /// Evaluates a batch of `(prompt, completion)` pairs (default calls [`Self::reward`]).
    fn reward_batch(&self, prompts: &[String], completions: &[String]) -> Vec<f32> {
        prompts
            .iter()
            .zip(completions.iter())
            .map(|(p, c)| self.reward(p, c))
            .collect()
    }
}

/// Rewards completions whose trimmed character length falls within `[min_chars, max_chars]`.
#[derive(Debug, Clone)]
pub struct LengthPenaltyReward {
    /// Inclusive minimum trimmed character length.
    pub min_chars: usize,
    /// Inclusive maximum trimmed character length.
    pub max_chars: usize,
    /// Reward granted when within bounds (default `+0.5`).
    pub in_range_reward: f32,
    /// Penalty applied when outside bounds (default `-0.5`).
    pub out_of_range_reward: f32,
}

impl Default for LengthPenaltyReward {
    fn default() -> Self {
        Self {
            min_chars: 20,
            max_chars: 800,
            in_range_reward: 0.5,
            out_of_range_reward: -0.5,
        }
    }
}

impl RewardFn for LengthPenaltyReward {
    fn reward(&self, _prompt: &str, completion: &str) -> f32 {
        let len = completion.trim().chars().count();
        if len >= self.min_chars && len <= self.max_chars {
            self.in_range_reward
        } else {
            self.out_of_range_reward
        }
    }

    fn name(&self) -> &str {
        "length"
    }
}

/// Checks well-formed `<think>...</think>` reasoning tags followed by a non-empty final answer.
#[derive(Debug, Clone, Default)]
pub struct ThinkFormatReward;

impl RewardFn for ThinkFormatReward {
    fn reward(&self, _prompt: &str, completion: &str) -> f32 {
        let open_count = completion.matches("<think>").count();
        let close_count = completion.matches("</think>").count();
        if open_count == 1 && close_count == 1 {
            if let (Some(open_idx), Some(close_idx)) =
                (completion.find("<think>"), completion.find("</think>"))
            {
                if open_idx < close_idx {
                    let think_body = completion[open_idx + "<think>".len()..close_idx].trim();
                    let answer_body = completion[close_idx + "</think>".len()..].trim();
                    if !think_body.is_empty() && !answer_body.is_empty() {
                        return 1.0;
                    }
                    return 0.25;
                }
            }
        }
        if close_count == 1 && open_count == 0 {
            if let Some(close_idx) = completion.find("</think>") {
                let before = completion[..close_idx].trim();
                let after = completion[close_idx + "</think>".len()..].trim();
                if !before.is_empty() && !after.is_empty() {
                    return 0.5;
                }
            }
        }
        -0.5
    }

    fn name(&self) -> &str {
        "format"
    }
}

/// Exact-match arithmetic verifier extracting `<a> <op> <b>` from `prompt` and checking the final
/// numeric answer in `completion`.
#[derive(Debug, Clone, Default)]
pub struct ArithmeticReward;

impl RewardFn for ArithmeticReward {
    fn reward(&self, prompt: &str, completion: &str) -> f32 {
        let Some(expected) = eval_prompt_arithmetic(prompt) else {
            return 0.0;
        };
        let answer_text = strip_think_block(completion);
        let Some(got) = extract_final_number(answer_text) else {
            return 0.0;
        };
        if (got - expected).abs() <= 1e-5 {
            1.0
        } else {
            0.0
        }
    }

    fn name(&self) -> &str {
        "arithmetic"
    }
}

/// Verifies whether `completion` (after stripping optional `<think>...</think>` and code fences)
/// parses as valid JSON.
#[derive(Debug, Clone, Default)]
pub struct JsonValidityReward;

impl RewardFn for JsonValidityReward {
    fn reward(&self, _prompt: &str, completion: &str) -> f32 {
        let stripped = strip_code_fence(strip_think_block(completion).trim());
        if stripped.is_empty() {
            return 0.0;
        }
        if serde_json::from_str::<serde_json::Value>(stripped).is_ok() {
            1.0
        } else {
            0.0
        }
    }

    fn name(&self) -> &str {
        "json"
    }
}

/// Weighted sum of multiple [`RewardFn`] components.
pub struct CompositeReward {
    label: String,
    components: Vec<(f32, Box<dyn RewardFn>)>,
}

impl CompositeReward {
    /// Creates a composite reward from `(weight, reward_fn)` pairs.
    pub fn new(components: Vec<(f32, Box<dyn RewardFn>)>) -> Self {
        let label = components
            .iter()
            .map(|(_, r)| r.name())
            .collect::<Vec<_>>()
            .join("+");
        Self { label, components }
    }
}

impl RewardFn for CompositeReward {
    fn reward(&self, prompt: &str, completion: &str) -> f32 {
        self.components
            .iter()
            .map(|(w, r)| w * r.reward(prompt, completion))
            .sum()
    }

    fn name(&self) -> &str {
        &self.label
    }
}

/// Constructs a built-in rule-based [`RewardFn`] from a name or comma-separated list of names.
///
/// Supported names: `length`, `format` (alias `think_format`), `arithmetic` (alias `arith`),
/// `json`. Example: `"format,length"` or `"arithmetic"`.
pub fn build_reward_fn(spec: &str) -> Result<Box<dyn RewardFn>> {
    let parts: Vec<&str> = spec
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if parts.is_empty() {
        return Err(TrainError::InvalidConfig(
            "reward specification cannot be empty; expected length|format|arithmetic|json"
                .to_string(),
        ));
    }

    let mut rewards: Vec<(f32, Box<dyn RewardFn>)> = Vec::with_capacity(parts.len());
    for name in parts {
        let item: Box<dyn RewardFn> = match name.to_ascii_lowercase().as_str() {
            "length" | "length_penalty" => Box::new(LengthPenaltyReward::default()),
            "format" | "think_format" | "think" => Box::new(ThinkFormatReward),
            "arithmetic" | "arith" => Box::new(ArithmeticReward),
            "json" | "json_valid" | "json_validity" => Box::new(JsonValidityReward),
            other => {
                return Err(TrainError::InvalidConfig(format!(
                    "unknown reward '{other}'; expected length|format|arithmetic|json"
                )));
            }
        };
        rewards.push((1.0, item));
    }

    if rewards.len() == 1 {
        Ok(rewards.remove(0).1)
    } else {
        Ok(Box::new(CompositeReward::new(rewards)))
    }
}

fn strip_think_block(text: &str) -> &str {
    if let Some(idx) = text.rfind("</think>") {
        &text[idx + "</think>".len()..]
    } else {
        text
    }
}

fn strip_code_fence(text: &str) -> &str {
    let trimmed = text.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        let body = match rest.find('\n') {
            Some(nl) => &rest[nl + 1..],
            None => rest,
        };
        if let Some(end) = body.rfind("```") {
            return body[..end].trim();
        }
        return body.trim();
    }
    trimmed
}

fn eval_prompt_arithmetic(prompt: &str) -> Option<f64> {
    let tokens = tokenize_math(prompt);
    let mut last_result = None;
    for window in tokens.windows(3) {
        if let (MathTok::Num(a), MathTok::Op(op), MathTok::Num(b)) =
            (&window[0], &window[1], &window[2])
        {
            let res = match op {
                '+' => Some(a + b),
                '-' => Some(a - b),
                '*' => Some(a * b),
                '/' if b.abs() > 1e-12 => Some(a / b),
                _ => None,
            };
            if let Some(val) = res {
                last_result = Some(val);
            }
        }
    }
    last_result
}

#[derive(Debug)]
enum MathTok {
    Num(f64),
    Op(char),
    Other,
}

fn tokenize_math(text: &str) -> Vec<MathTok> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let unary_minus = b == b'-'
            && i + 1 < bytes.len()
            && bytes[i + 1].is_ascii_digit()
            && !matches!(out.last(), Some(MathTok::Num(_)));
        if b.is_ascii_digit() || unary_minus {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            if let Ok(v) = text[start..i].parse::<f64>() {
                out.push(MathTok::Num(v));
            } else {
                out.push(MathTok::Other);
            }
        } else if matches!(b, b'+' | b'-' | b'*' | b'/') {
            out.push(MathTok::Op(b as char));
            i += 1;
        } else {
            out.push(MathTok::Other);
            i += 1;
        }
    }
    out
}

fn extract_final_number(text: &str) -> Option<f64> {
    tokenize_math(text)
        .into_iter()
        .rev()
        .find_map(|tok| match tok {
            MathTok::Num(v) => Some(v),
            _ => None,
        })
}
