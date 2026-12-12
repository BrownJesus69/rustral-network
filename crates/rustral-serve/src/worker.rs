//! Dedicated single-worker FIFO inference queue with bounded admission and cancellation.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc as std_mpsc, Arc};
use std::thread;

use rustral_tokenizer::RustralTokenizer;
use tokio::sync::{mpsc as tokio_mpsc, OwnedSemaphorePermit, Semaphore};

use crate::decoder::{IncrementalDecoder, StopFilter};
use crate::error::{Result, ServeError};
use crate::tool_parser::{ParseEvent, ToolCallParser};

/// Outcome returned by [`TokenSource::generate_tokens`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// Generation ended at the EOS token (or the token source exhausted its tokens).
    Eos,
    /// Generation stopped because `max_tokens` new tokens were produced.
    MaxTokens,
    /// Generation stopped early because `cancelled` became `true` or `on_token` returned `false`.
    Cancelled,
}

/// Generation parameters forwarded to a [`TokenSource`] for one request.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerationParams {
    /// Maximum number of completion tokens to generate.
    pub max_tokens: usize,
    /// Sampling temperature (`0.0` uses greedy argmax decoding).
    pub temperature: f64,
    /// Nucleus sampling cumulative probability threshold in `(0.0, 1.0]`.
    pub top_p: f64,
    /// Optional top-k cutoff (`0` disables top-k filtering).
    pub top_k: usize,
    /// Repetition penalty applied to seen token IDs (`1.0` disables).
    pub repetition_penalty: f64,
    /// RNG seed for sampling.
    pub seed: u64,
    /// EOS token ID that terminates decoding when sampled.
    pub eos_token_id: u32,
}

/// Synchronous token generator executed on the dedicated inference worker thread.
///
/// Production code uses [`crate::ModelTokenSource`] backed by `RustralModel`.
/// Tests may inject scripted implementations to verify streaming, parsing, queueing,
/// and cancellation without depending on model weights.
pub trait TokenSource: Send + 'static {
    /// Decodes tokens autoregressively for `prompt_tokens`, invoking `on_token(id)` for
    /// each generated non-EOS token.
    ///
    /// Implementations should check `cancelled.load(Ordering::Acquire)` before each step
    /// and stop immediately when `cancelled` is `true` or `on_token` returns `false`.
    fn generate_tokens(
        &self,
        prompt_tokens: &[u32],
        params: &GenerationParams,
        cancelled: &AtomicBool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<StopReason>;
}

/// Events streamed from the inference worker back to an async HTTP handler.
#[derive(Debug)]
pub enum WorkerEvent {
    /// One parsed content, reasoning, or tool-call delta.
    Parsed(ParseEvent),
    /// Normal completion summary.
    Done {
        /// OpenAI finish reason (`"stop"`, `"length"`, or `"tool_calls"`).
        finish_reason: &'static str,
        /// Number of newly generated completion tokens.
        completion_tokens: usize,
    },
    /// Unrecoverable inference failure.
    Error(String),
}

/// Job submitted by a handler to the FIFO inference worker.
pub struct InferenceRequest {
    /// Encoded prompt token IDs.
    pub prompt_tokens: Vec<u32>,
    /// Sampling and stopping parameters.
    pub params: GenerationParams,
    /// Stop strings that halt generation immediately on match.
    pub stop_sequences: Vec<String>,
    /// Whether the formatted prompt already opened `<think>\n`.
    pub open_thinking: bool,
}

struct QueuedJob {
    request: InferenceRequest,
    cancelled: Arc<AtomicBool>,
    event_tx: tokio_mpsc::Sender<WorkerEvent>,
    _permit: OwnedSemaphorePermit,
}

/// RAII guard that marks a generation job cancelled if the HTTP client disconnects or
/// the handler future/stream is dropped before completion.
#[derive(Debug)]
pub struct CancelGuard {
    cancelled: Arc<AtomicBool>,
    completed: bool,
}

impl CancelGuard {
    /// Marks the job as normally completed so dropping the guard does not signal cancellation.
    pub fn mark_completed(&mut self) {
        self.completed = true;
    }
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if !self.completed {
            self.cancelled.store(true, Ordering::Release);
        }
    }
}

/// Active handle for receiving [`WorkerEvent`]s from a single enqueued inference job.
#[derive(Debug)]
pub struct GenerationStream {
    /// Async receiver yielding parsed events and completion metadata.
    pub rx: tokio_mpsc::Receiver<WorkerEvent>,
    /// Cancellation guard; dropping this stream cancels the worker job promptly.
    pub cancel_guard: CancelGuard,
}

/// Cloneable handle to the dedicated single-model FIFO inference worker thread.
#[derive(Debug, Clone)]
pub struct WorkerHandle {
    tx: std_mpsc::Sender<QueuedJob>,
    permits: Arc<Semaphore>,
    max_queue: usize,
}

impl WorkerHandle {
    /// Spawns a dedicated OS worker thread owning `source` and serving up to
    /// `1` active + `max_queue` queued requests in strict FIFO order.
    pub fn spawn(
        source: Box<dyn TokenSource>,
        tokenizer: Arc<RustralTokenizer>,
        max_queue: usize,
    ) -> Result<Self> {
        let (tx, rx) = std_mpsc::channel::<QueuedJob>();
        let capacity = max_queue.saturating_add(1);
        let permits = Arc::new(Semaphore::new(capacity));

        thread::Builder::new()
            .name("rustral-inference-worker".to_owned())
            .spawn(move || worker_loop(source, tokenizer, rx))
            .map_err(|err| {
                ServeError::Internal(format!("failed to spawn inference worker thread: {err}"))
            })?;

        Ok(Self {
            tx,
            permits,
            max_queue,
        })
    }

    /// Attempts to admit and enqueue an inference request without blocking.
    ///
    /// Returns [`ServeError::QueueFull`] immediately when the active slot and all
    /// `max_queue` waiting slots are occupied.
    pub fn try_submit(&self, request: InferenceRequest) -> Result<GenerationStream> {
        let permit = self.permits.clone().try_acquire_owned().map_err(|_| {
            ServeError::QueueFull(format!(
                "server busy: all {} queue slots are occupied",
                self.max_queue
            ))
        })?;

        let (event_tx, event_rx) = tokio_mpsc::channel(64);
        let cancelled = Arc::new(AtomicBool::new(false));
        let job = QueuedJob {
            request,
            cancelled: Arc::clone(&cancelled),
            event_tx,
            _permit: permit,
        };

        self.tx.send(job).map_err(|_| {
            ServeError::Internal("inference worker thread has terminated".to_owned())
        })?;

        Ok(GenerationStream {
            rx: event_rx,
            cancel_guard: CancelGuard {
                cancelled,
                completed: false,
            },
        })
    }
}

fn worker_loop(
    source: Box<dyn TokenSource>,
    tokenizer: Arc<RustralTokenizer>,
    rx: std_mpsc::Receiver<QueuedJob>,
) {
    while let Ok(job) = rx.recv() {
        if job.cancelled.load(Ordering::Acquire) {
            tracing::debug!("skipping queued request cancelled before execution");
            continue;
        }
        run_job(source.as_ref(), &tokenizer, job);
    }
    tracing::debug!("inference worker thread exiting cleanly");
}

fn run_job(source: &dyn TokenSource, tokenizer: &RustralTokenizer, job: QueuedJob) {
    let QueuedJob {
        request,
        cancelled,
        event_tx,
        _permit,
    } = job;

    let mut decoder = IncrementalDecoder::new(tokenizer);
    let mut stop_filter = StopFilter::new(request.stop_sequences);
    let mut parser = ToolCallParser::with_open_thinking(request.open_thinking);
    let mut completion_tokens: usize = 0;
    let mut decode_error: Option<String> = None;
    let mut client_disconnected = false;

    let gen_result = source.generate_tokens(
        &request.prompt_tokens,
        &request.params,
        &cancelled,
        &mut |token_id| {
            if cancelled.load(Ordering::Acquire) {
                client_disconnected = true;
                return false;
            }
            completion_tokens += 1;

            let maybe_text = match decoder.push(token_id) {
                Ok(t) => t,
                Err(err) => {
                    decode_error = Some(err.to_string());
                    return false;
                }
            };

            if let Some(text) = maybe_text {
                let (safe_text, matched_stop) = stop_filter.push(&text);
                if !emit_parsed(&mut parser, &safe_text, &event_tx) {
                    client_disconnected = true;
                    return false;
                }
                if matched_stop {
                    return false;
                }
            }
            true
        },
    );

    if client_disconnected || cancelled.load(Ordering::Acquire) {
        tracing::debug!(completion_tokens, "generation cancelled by client");
        return;
    }

    if let Some(err_msg) = decode_error {
        tracing::error!(error = %err_msg, "incremental token decoding failed");
        let _ = event_tx.blocking_send(WorkerEvent::Error(err_msg));
        return;
    }

    let stop_reason = match gen_result {
        Ok(reason) => reason,
        Err(err) => {
            tracing::error!(error = %err, "token generation failed");
            let _ = event_tx.blocking_send(WorkerEvent::Error(err.to_string()));
            return;
        }
    };

    if !stop_filter.is_triggered() {
        match decoder.finish() {
            Ok(Some(tail)) => {
                let (safe_tail, _) = stop_filter.push(&tail);
                if !emit_parsed(&mut parser, &safe_tail, &event_tx) {
                    return;
                }
            }
            Ok(None) => {}
            Err(err) => {
                tracing::error!(error = %err, "final token decoding flush failed");
                let _ = event_tx.blocking_send(WorkerEvent::Error(err.to_string()));
                return;
            }
        }
        let leftover = stop_filter.finish();
        if !emit_parsed(&mut parser, &leftover, &event_tx) {
            return;
        }
    }

    for ev in parser.finish() {
        if event_tx.blocking_send(WorkerEvent::Parsed(ev)).is_err() {
            return;
        }
    }

    let finish_reason = if parser.tool_call_count() > 0 {
        "tool_calls"
    } else if stop_filter.is_triggered() {
        "stop"
    } else {
        match stop_reason {
            StopReason::MaxTokens => "length",
            StopReason::Eos | StopReason::Cancelled => "stop",
        }
    };

    let _ = event_tx.blocking_send(WorkerEvent::Done {
        finish_reason,
        completion_tokens,
    });
}

fn emit_parsed(
    parser: &mut ToolCallParser,
    text: &str,
    event_tx: &tokio_mpsc::Sender<WorkerEvent>,
) -> bool {
    if text.is_empty() {
        return true;
    }
    for ev in parser.push(text) {
        if event_tx.blocking_send(WorkerEvent::Parsed(ev)).is_err() {
            return false;
        }
    }
    true
}
