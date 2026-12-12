//! Startup run summary table and throughput / VRAM-cliff monitoring (addresses upstream #966).

use std::time::Instant;

use rustral_model::RustralConfig;
use tracing::{info, warn};

use crate::device::TrainDType;
use crate::preset::{Preset, TrainMode};

/// Parameter counts for a [`RustralConfig`] (including active MoE parameters and trainable count).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParamCounts {
    /// Total model parameters across all layers and experts.
    pub total: usize,
    /// Active parameters per forward token (`< total` for MoE models).
    pub active: usize,
    /// Parameters optimized by `AdamW` (equals `total` for pretrain/SFT, or LoRA count for LoRA).
    pub trainable: usize,
}

/// Computes exact parameter counts for a [`RustralConfig`].
pub fn compute_param_counts(config: &RustralConfig, trainable: usize) -> ParamCounts {
    let h = config.hidden_size;
    let q_dim = config.num_attention_heads * config.head_dim;
    let kv_dim = config.num_key_value_heads * config.head_dim;

    let embed = config.vocab_size * h;
    let lm_head = if config.tie_word_embeddings { 0 } else { embed };
    let final_norm = h;

    let attn_per_layer = h * q_dim + h * kv_dim + h * kv_dim + q_dim * h + 2 * config.head_dim;
    let norms_per_layer = 2 * h;

    let (mlp_total_per_layer, mlp_active_per_layer) = if config.use_moe {
        let gate = h * config.num_experts;
        let one_expert = 3 * h * config.moe_intermediate_size;
        (
            gate + one_expert * config.num_experts,
            gate + one_expert * config.num_experts_per_tok,
        )
    } else {
        let dense = 3 * h * config.intermediate_size;
        (dense, dense)
    };

    let base_non_layer = embed + lm_head + final_norm;
    let total = base_non_layer
        + config.num_hidden_layers * (attn_per_layer + norms_per_layer + mlp_total_per_layer);
    let active = base_non_layer
        + config.num_hidden_layers * (attn_per_layer + norms_per_layer + mlp_active_per_layer);

    ParamCounts {
        total,
        active,
        trainable,
    }
}

/// Structured startup summary printed once at the beginning of a training run.
#[derive(Debug, Clone)]
pub struct RunSummary {
    /// Training mode (`pretrain`, `sft`, `lora`).
    pub mode: TrainMode,
    /// Optional preset name.
    pub preset: Option<Preset>,
    /// Model parameter counts.
    pub params: ParamCounts,
    /// Whether the model uses MoE layers.
    pub use_moe: bool,
    /// Tokens processed per optimizer step (`batch_size * accum_steps * max_seq_len`).
    pub tokens_per_opt_step: usize,
    /// Total planned optimizer steps.
    pub total_steps: usize,
    /// Total planned epochs.
    pub epochs: u64,
    /// Sequence length cap.
    pub max_seq_len: usize,
    /// Active training dtype.
    pub dtype: TrainDType,
    /// Active compute device label.
    pub device: String,
}

impl RunSummary {
    /// Formats the startup run summary as a human-readable ASCII table.
    pub fn format_table(&self) -> String {
        let preset_str = self
            .preset
            .map(|p| p.as_str().to_string())
            .unwrap_or_else(|| "custom".to_string());
        let params_str = if self.use_moe && self.params.active < self.params.total {
            format!(
                "{} ({:.2}M total, {:.2}M active)",
                self.params.total,
                self.params.total as f64 / 1e6,
                self.params.active as f64 / 1e6
            )
        } else {
            format!(
                "{} ({:.2}M)",
                self.params.total,
                self.params.total as f64 / 1e6
            )
        };
        let trainable_str = format!(
            "{} ({:.3}M)",
            self.params.trainable,
            self.params.trainable as f64 / 1e6
        );
        let weight_mb =
            (self.params.total * self.dtype.bytes_per_elem()) as f64 / (1024.0 * 1024.0);

        [
            "+------------------------+--------------------------------------------+".to_string(),
            "| Rustral Training Run Summary                                        |".to_string(),
            "+------------------------+--------------------------------------------+".to_string(),
            format!("| {:<22} | {:<42} |", "Mode", self.mode),
            format!("| {:<22} | {:<42} |", "Preset", preset_str),
            format!("| {:<22} | {:<42} |", "Model params", params_str),
            format!("| {:<22} | {:<42} |", "Trainable params", trainable_str),
            format!(
                "| {:<22} | {:<42} |",
                "Est. weights memory",
                format!("{weight_mb:.2} MiB")
            ),
            format!(
                "| {:<22} | {:<42} |",
                "Tokens / opt step", self.tokens_per_opt_step
            ),
            format!("| {:<22} | {:<42} |", "Total steps", self.total_steps),
            format!("| {:<22} | {:<42} |", "Epochs", self.epochs),
            format!("| {:<22} | {:<42} |", "Max seq len", self.max_seq_len),
            format!("| {:<22} | {:<42} |", "Dtype", self.dtype),
            format!("| {:<22} | {:<42} |", "Device", self.device),
            "+------------------------+--------------------------------------------+".to_string(),
        ]
        .join("\n")
    }

    /// Logs the formatted startup summary table via `tracing::info!`.
    pub fn log(&self) {
        info!("\n{}", self.format_table());
    }
}

/// Measured throughput statistics for a single optimizer step.
#[derive(Debug, Clone, Copy)]
pub struct StepThroughput {
    /// Tokens per second over the latest optimizer step.
    pub step_tok_per_sec: f64,
    /// Cumulative average tokens per second across the run so far.
    pub avg_tok_per_sec: f64,
    /// Estimated remaining run time in minutes.
    pub eta_minutes: f64,
    /// `true` if throughput fell below 25% of peak observed speed (VRAM cliff warning).
    pub vram_cliff_detected: bool,
}

/// Tracks tokens/s, logs the 20-step measured ETA, and warns on >75% throughput collapse.
#[derive(Debug)]
pub struct ThroughputMonitor {
    start: Instant,
    last_step: Instant,
    steps_seen: usize,
    tokens_seen: usize,
    best_tok_per_sec: f64,
    reported_20_step: bool,
    batch_size: Option<usize>,
    max_seq_len: Option<usize>,
}

impl ThroughputMonitor {
    /// Creates a new monitor anchored at `Instant::now()`.
    pub fn new() -> Self {
        let now = Instant::now();
        Self {
            start: now,
            last_step: now,
            steps_seen: 0,
            tokens_seen: 0,
            best_tok_per_sec: 0.0,
            reported_20_step: false,
            batch_size: None,
            max_seq_len: None,
        }
    }

    /// Attaches current `--batch-size` and `--max-seq-len` so VRAM-cliff warnings include
    /// actionable batch-reduction guidance.
    pub fn with_batch_context(mut self, batch_size: usize, max_seq_len: usize) -> Self {
        self.batch_size = Some(batch_size);
        self.max_seq_len = Some(max_seq_len);
        self
    }

    /// Records completion of an optimizer step covering `step_tokens` tokens.
    pub fn record_step(
        &mut self,
        current_step: usize,
        total_steps: usize,
        step_tokens: usize,
    ) -> StepThroughput {
        let now = Instant::now();
        let step_secs = now.duration_since(self.last_step).as_secs_f64().max(1e-9);
        let total_secs = now.duration_since(self.start).as_secs_f64().max(1e-9);
        self.last_step = now;
        self.steps_seen += 1;
        self.tokens_seen += step_tokens;

        let step_tok_per_sec = (step_tokens as f64) / step_secs;
        let avg_tok_per_sec = (self.tokens_seen as f64) / total_secs;
        let remaining_steps = total_steps.saturating_sub(current_step);
        let secs_per_step = total_secs / (self.steps_seen as f64);
        let eta_minutes = (secs_per_step * (remaining_steps as f64)) / 60.0;

        if self.steps_seen == 20 && !self.reported_20_step {
            self.reported_20_step = true;
            info!(
                "throughput after 20 steps: {:.1} tokens/s | estimated remaining ETA: {:.2} min ({} steps left)",
                avg_tok_per_sec, eta_minutes, remaining_steps
            );
        }

        let vram_cliff_detected = self.steps_seen >= 5
            && self.best_tok_per_sec > 0.0
            && step_tok_per_sec < 0.25 * self.best_tok_per_sec;
        if vram_cliff_detected {
            match (self.batch_size, self.max_seq_len) {
                (Some(bs), Some(seq)) => {
                    let suggested_bs = (bs / 2).max(1);
                    warn!(
                        "WARNING: throughput fell to {:.1} tokens/s (< 25% of best {:.1} tokens/s) — possible VRAM cliff / swapping (current --batch-size {} --max-seq-len {}; try a smaller batch such as --batch-size {} with larger --accum-steps)",
                        step_tok_per_sec, self.best_tok_per_sec, bs, seq, suggested_bs
                    );
                }
                _ => {
                    warn!(
                        "WARNING: throughput fell to {:.1} tokens/s (< 25% of best {:.1} tokens/s) — possible VRAM cliff / swapping; try a smaller --batch-size",
                        step_tok_per_sec, self.best_tok_per_sec
                    );
                }
            }
        }

        if step_tok_per_sec > self.best_tok_per_sec {
            self.best_tok_per_sec = step_tok_per_sec;
        }

        StepThroughput {
            step_tok_per_sec,
            avg_tok_per_sec,
            eta_minutes,
            vram_cliff_detected,
        }
    }
}

impl Default for ThroughputMonitor {
    fn default() -> Self {
        Self::new()
    }
}
