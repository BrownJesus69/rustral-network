//! Training loop phase profiler and single-step per-op breakdown logger (`--profile` / `RUSTRAL_PROFILE=1`).

use std::time::Instant;

use candle_core::Device;
use rustral_model::LayerBreakdown;
use tracing::info;

use crate::error::Result;

/// Wall-time phase breakdown (in milliseconds) for one optimizer step (or accumulated window).
#[derive(Debug, Clone, Copy, Default)]
pub struct StepPhaseTimings {
    /// Dataset read, tokenization, and batch collation time on CPU (ms).
    pub data_load_ms: f64,
    /// Host-to-device tensor transfer time (ms).
    pub h2d_ms: f64,
    /// Model forward pass time (ms).
    pub forward_ms: f64,
    /// Loss computation time (ms).
    pub loss_ms: f64,
    /// Backward pass and gradient accumulation time (ms).
    pub backward_ms: f64,
    /// Global gradient norm and clipping time (ms).
    pub grad_clip_ms: f64,
    /// Optimizer parameter update step time (ms).
    pub optim_step_ms: f64,
}

impl StepPhaseTimings {
    /// Returns the sum of all tracked phases (ms).
    pub fn total_ms(&self) -> f64 {
        self.data_load_ms
            + self.h2d_ms
            + self.forward_ms
            + self.loss_ms
            + self.backward_ms
            + self.grad_clip_ms
            + self.optim_step_ms
    }

    /// Accumulates another timing record into `self`.
    pub fn add_assign(&mut self, other: &Self) {
        self.data_load_ms += other.data_load_ms;
        self.h2d_ms += other.h2d_ms;
        self.forward_ms += other.forward_ms;
        self.loss_ms += other.loss_ms;
        self.backward_ms += other.backward_ms;
        self.grad_clip_ms += other.grad_clip_ms;
        self.optim_step_ms += other.optim_step_ms;
    }

    /// Formats average ms/step and percentage share per phase over `steps` optimizer steps.
    pub fn format_average(&self, steps: usize) -> String {
        let denom = steps.max(1) as f64;
        let avg = Self {
            data_load_ms: self.data_load_ms / denom,
            h2d_ms: self.h2d_ms / denom,
            forward_ms: self.forward_ms / denom,
            loss_ms: self.loss_ms / denom,
            backward_ms: self.backward_ms / denom,
            grad_clip_ms: self.grad_clip_ms / denom,
            optim_step_ms: self.optim_step_ms / denom,
        };
        let total = avg.total_ms().max(1e-9);
        let pct = |v: f64| 100.0 * v / total;
        format!(
            "total={:.2}ms/step | data={:.2}ms ({:.1}%) | h2d={:.2}ms ({:.1}%) | fwd={:.2}ms ({:.1}%) | loss={:.2}ms ({:.1}%) | bwd={:.2}ms ({:.1}%) | clip={:.2}ms ({:.1}%) | opt={:.2}ms ({:.1}%)",
            total,
            avg.data_load_ms,
            pct(avg.data_load_ms),
            avg.h2d_ms,
            pct(avg.h2d_ms),
            avg.forward_ms,
            pct(avg.forward_ms),
            avg.loss_ms,
            pct(avg.loss_ms),
            avg.backward_ms,
            pct(avg.backward_ms),
            avg.grad_clip_ms,
            pct(avg.grad_clip_ms),
            avg.optim_step_ms,
            pct(avg.optim_step_ms),
        )
    }
}

/// Checks whether profiling is enabled via explicit flag or `RUSTRAL_PROFILE=1`.
pub fn is_profile_env_enabled() -> bool {
    std::env::var("RUSTRAL_PROFILE").is_ok_and(|raw| {
        let v = raw.trim();
        v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes")
    })
}

/// Manages synchronized per-phase profiling and one-shot per-op layer breakdown logging.
#[derive(Debug)]
pub struct TrainProfiler {
    enabled: bool,
    interval_sum: StepPhaseTimings,
    interval_steps: usize,
    layer_breakdown_logged: bool,
}

impl TrainProfiler {
    /// Creates a profiler enabled when `flag || RUSTRAL_PROFILE=1`.
    pub fn new(flag: bool) -> Self {
        Self {
            enabled: flag || is_profile_env_enabled(),
            interval_sum: StepPhaseTimings::default(),
            interval_steps: 0,
            layer_breakdown_logged: false,
        }
    }

    /// Returns `true` when profiling is active.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Synchronizes `device` when profiling is enabled so GPU work is attributed accurately.
    pub fn sync(&self, device: &Device) -> Result<()> {
        if self.enabled {
            device.synchronize()?;
        }
        Ok(())
    }

    /// Starts a timer when profiling is enabled.
    pub fn start(&self) -> Option<Instant> {
        self.enabled.then(Instant::now)
    }

    /// Synchronizes `device` and returns elapsed milliseconds since `start` (or `0.0` if disabled).
    pub fn finish(&self, start: Option<Instant>, device: &Device) -> Result<f64> {
        let Some(t0) = start else {
            return Ok(0.0);
        };
        device.synchronize()?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// Returns `true` on the single step where a detailed per-op forward breakdown should run
    /// (step 2 to avoid cold-start kernel JIT skew, or step 1 if `total_steps == 1`).
    pub fn should_capture_layer_breakdown(&self, next_step: usize, total_steps: usize) -> bool {
        if !self.enabled || self.layer_breakdown_logged {
            return false;
        }
        let target_step = if total_steps >= 2 { 2 } else { 1 };
        next_step == target_step
    }

    /// Logs the one-shot per-op forward breakdown and marks it captured.
    pub fn log_layer_breakdown(&mut self, step: usize, breakdown: &LayerBreakdown) {
        self.layer_breakdown_logged = true;
        info!("profile_ops step={} {}", step, breakdown.format_summary());
    }

    /// Records one completed optimizer step's timings into the current log-interval window.
    pub fn record_step(&mut self, timings: &StepPhaseTimings) {
        if !self.enabled {
            return;
        }
        self.interval_sum.add_assign(timings);
        self.interval_steps += 1;
    }

    /// Logs averaged phase timings for the current interval and resets the interval accumulators.
    pub fn log_interval(&mut self, step: usize) {
        if !self.enabled || self.interval_steps == 0 {
            return;
        }
        info!(
            "profile step={} (avg over {} steps): {}",
            step,
            self.interval_steps,
            self.interval_sum.format_average(self.interval_steps)
        );
        self.interval_sum = StepPhaseTimings::default();
        self.interval_steps = 0;
    }
}
