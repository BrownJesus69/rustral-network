//! Chunked per-token log-probability computation (fixes upstream #827, #758, #845).
//!
//! Computes `log_softmax(logits).gather(labels)` along chunks of the sequence dimension so peak
//! intermediate memory is bounded by `B * chunk * V` rather than `B * T * V`.

use std::sync::atomic::{AtomicUsize, Ordering};

use candle_core::{DType, Module, Tensor, D};
use candle_nn::ops::log_softmax;
use candle_nn::Linear;

use crate::error::{Result, TrainError};

/// Default sequence chunk length for chunked `log_softmax` projection.
pub const DEFAULT_LOGPROB_CHUNK: usize = 256;

/// Linear projection from hidden states `[B, C, H]` to vocabulary logits `[B, C, V]`.
pub trait LogitsProjector {
    /// Output vocabulary dimension `V`.
    fn vocab_size(&self) -> usize;

    /// Projects a sequence chunk `hidden_chunk` (`[B, C, H]`) into logits (`[B, C, V]`).
    fn project(&self, hidden_chunk: &Tensor) -> candle_core::Result<Tensor>;
}

impl LogitsProjector for Linear {
    fn vocab_size(&self) -> usize {
        self.weight().dims().first().copied().unwrap_or(0)
    }

    fn project(&self, hidden_chunk: &Tensor) -> candle_core::Result<Tensor> {
        self.forward(hidden_chunk)
    }
}

/// Instrumenting wrapper around a [`LogitsProjector`] that records the largest projected logits
/// tensor element count across all chunk invocations.
#[derive(Debug)]
pub struct CountingProjector<'a, P: LogitsProjector> {
    inner: &'a P,
    max_elems: AtomicUsize,
    calls: AtomicUsize,
}

impl<'a, P: LogitsProjector> CountingProjector<'a, P> {
    /// Wraps `inner` with element-count instrumentation.
    pub fn new(inner: &'a P) -> Self {
        Self {
            inner,
            max_elems: AtomicUsize::new(0),
            calls: AtomicUsize::new(0),
        }
    }

    /// Maximum `elem_count()` observed on any projected logits chunk.
    pub fn max_elems(&self) -> usize {
        self.max_elems.load(Ordering::Relaxed)
    }

    /// Total number of chunk projections executed.
    pub fn call_count(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }
}

impl<P: LogitsProjector> LogitsProjector for CountingProjector<'_, P> {
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn project(&self, hidden_chunk: &Tensor) -> candle_core::Result<Tensor> {
        let logits = self.inner.project(hidden_chunk)?;
        self.max_elems
            .fetch_max(logits.elem_count(), Ordering::Relaxed);
        self.calls.fetch_add(1, Ordering::Relaxed);
        Ok(logits)
    }
}

/// Computes differentiable per-token log-probabilities `[B, T]` (`F32`) in sequence chunks of at
/// most `chunk` positions.
///
/// - When `lm_head` is `Some(head)`, `hidden_or_logits` has shape `[B, T, H]` and each chunk
///   `[B, C, H]` is projected via `head` before `log_softmax` so the full `[B, T, V]` tensor is
///   never materialized.
/// - When `lm_head` is `None`, `hidden_or_logits` is already logits of shape `[B, T, V]` and
///   `log_softmax` + `gather` are still executed in `[B, C, V]` chunks.
/// - Negative entries in `labels` (such as `-100`) are safely clamped to token `0` for `gather`
///   and should be zeroed out by the caller's loss mask.
pub fn token_logprobs(
    hidden_or_logits: &Tensor,
    lm_head: Option<&Linear>,
    labels: &Tensor,
    chunk: usize,
) -> Result<Tensor> {
    let mut peak = 0usize;
    token_logprobs_observed(hidden_or_logits, lm_head, labels, chunk, &mut peak)
}

/// Same as [`token_logprobs`], generalized over [`LogitsProjector`] and recording the peak
/// intermediate tensor element count across every chunk into `peak_elems`.
pub fn token_logprobs_observed<P: LogitsProjector>(
    hidden_or_logits: &Tensor,
    lm_head: Option<&P>,
    labels: &Tensor,
    chunk: usize,
    peak_elems: &mut usize,
) -> Result<Tensor> {
    if chunk == 0 {
        return Err(TrainError::InvalidConfig(
            "logprob chunk size must be >= 1".to_string(),
        ));
    }

    let (bsz, seq_len, last_dim) = hidden_or_logits.dims3()?;
    let (label_b, label_t) = labels.dims2()?;
    if bsz != label_b || seq_len != label_t {
        return Err(TrainError::InvalidConfig(format!(
            "token_logprobs shape mismatch: input [{bsz}, {seq_len}, {last_dim}] vs labels [{label_b}, {label_t}]"
        )));
    }

    let vocab_size = match lm_head {
        Some(head) => head.vocab_size(),
        None => last_dim,
    };
    if vocab_size == 0 {
        return Err(TrainError::InvalidConfig(
            "vocab_size must be >= 1".to_string(),
        ));
    }

    let device = hidden_or_logits.device();
    if bsz == 0 || seq_len == 0 {
        return Ok(Tensor::zeros((bsz, seq_len), DType::F32, device)?);
    }

    let safe_labels = sanitize_labels_u32(labels, vocab_size, bsz, seq_len)?;
    let num_chunks = seq_len.div_ceil(chunk);
    let mut chunk_outputs = Vec::with_capacity(num_chunks);

    let mut start = 0usize;
    while start < seq_len {
        let len = (seq_len - start).min(chunk);
        let slice = hidden_or_logits.narrow(1, start, len)?.contiguous()?;
        let chunk_logits = match lm_head {
            Some(head) => head.project(&slice)?,
            None => slice,
        };
        *peak_elems = (*peak_elems).max(chunk_logits.elem_count());

        let chunk_logits_f32 = chunk_logits.to_dtype(DType::F32)?;
        *peak_elems = (*peak_elems).max(chunk_logits_f32.elem_count());

        let chunk_log_probs = log_softmax(&chunk_logits_f32, D::Minus1)?;
        *peak_elems = (*peak_elems).max(chunk_log_probs.elem_count());

        let label_chunk = safe_labels
            .narrow(1, start, len)?
            .contiguous()?
            .unsqueeze(2)?;
        let gathered = chunk_log_probs
            .contiguous()?
            .gather(&label_chunk, 2)?
            .squeeze(2)?;
        *peak_elems = (*peak_elems).max(gathered.elem_count());

        chunk_outputs.push(gathered);
        start += len;
    }

    if chunk_outputs.len() == 1 {
        Ok(chunk_outputs.remove(0))
    } else {
        Ok(Tensor::cat(&chunk_outputs, 1)?)
    }
}

fn sanitize_labels_u32(
    labels: &Tensor,
    vocab_size: usize,
    bsz: usize,
    seq_len: usize,
) -> Result<Tensor> {
    let flat: Vec<i64> = labels
        .to_dtype(DType::I64)?
        .contiguous()?
        .flatten_all()?
        .to_vec1()?;
    let mut safe = Vec::with_capacity(flat.len());
    for label in flat {
        if label < 0 {
            safe.push(0_u32);
        } else if (label as usize) < vocab_size {
            safe.push(label as u32);
        } else {
            return Err(TrainError::InvalidConfig(format!(
                "label token ID {label} out of range for vocab_size {vocab_size}"
            )));
        }
    }
    Ok(Tensor::from_vec(safe, (bsz, seq_len), labels.device())?)
}
