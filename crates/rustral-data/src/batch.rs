//! Sample, collated tensor [`Batch`], and [`Collator`].

use candle_core::{Device, Tensor};

use crate::error::{DataError, Result};
use crate::stats::IGNORE_INDEX;

/// A single tokenized training sample with aligned input IDs and supervision labels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sample {
    /// Token IDs of length `T`.
    pub input_ids: Vec<i64>,
    /// Label token IDs of length `T`, with [`IGNORE_INDEX`] (`-100`) on masked positions.
    pub labels: Vec<i64>,
}

/// Collated batch of CPU `I64` tensors with shape `[B, T]`.
#[derive(Debug)]
pub struct Batch {
    /// Input token IDs tensor of shape `[B, T]` (`DType::I64`).
    pub input_ids: Tensor,
    /// Supervision labels tensor of shape `[B, T]` (`DType::I64`).
    pub labels: Tensor,
}

impl Batch {
    /// Returns `(batch_size, seq_len)` from the `input_ids` tensor shape.
    pub fn dims(&self) -> Result<(usize, usize)> {
        Ok(self.input_ids.dims2()?)
    }
}

/// Collates [`Sample`] slices into [`Batch`] tensors on CPU.
#[derive(Debug, Default, Clone, Copy)]
pub struct Collator;

impl Collator {
    /// Collates fixed-length samples into `[B, T]` `I64` CPU tensors.
    pub fn collate(samples: &[Sample]) -> Result<Batch> {
        let first = samples.first().ok_or(DataError::EmptyBatch)?;
        let seq_len = first.input_ids.len();
        let batch_size = samples.len();

        let mut flat_ids = Vec::with_capacity(batch_size * seq_len);
        let mut flat_labels = Vec::with_capacity(batch_size * seq_len);

        for sample in samples {
            if sample.input_ids.len() != sample.labels.len() {
                return Err(DataError::MismatchedSampleFields {
                    input_len: sample.input_ids.len(),
                    label_len: sample.labels.len(),
                });
            }
            if sample.input_ids.len() != seq_len {
                return Err(DataError::MismatchedSequenceLength {
                    expected: seq_len,
                    actual: sample.input_ids.len(),
                });
            }
            flat_ids.extend_from_slice(&sample.input_ids);
            flat_labels.extend_from_slice(&sample.labels);
        }

        let input_ids = Tensor::from_vec(flat_ids, (batch_size, seq_len), &Device::Cpu)?;
        let labels = Tensor::from_vec(flat_labels, (batch_size, seq_len), &Device::Cpu)?;
        Ok(Batch { input_ids, labels })
    }

    /// Collates variable-length samples by right-padding to the longest sample
    /// in the batch with `pad_id` (and [`IGNORE_INDEX`] for labels).
    pub fn collate_padded(samples: &[Sample], pad_id: i64) -> Result<Batch> {
        if samples.is_empty() {
            return Err(DataError::EmptyBatch);
        }
        let mut max_len = 0usize;
        for sample in samples {
            if sample.input_ids.len() != sample.labels.len() {
                return Err(DataError::MismatchedSampleFields {
                    input_len: sample.input_ids.len(),
                    label_len: sample.labels.len(),
                });
            }
            max_len = max_len.max(sample.input_ids.len());
        }

        let batch_size = samples.len();
        let mut flat_ids = Vec::with_capacity(batch_size * max_len);
        let mut flat_labels = Vec::with_capacity(batch_size * max_len);
        for sample in samples {
            flat_ids.extend_from_slice(&sample.input_ids);
            flat_ids.resize(flat_ids.len() + (max_len - sample.input_ids.len()), pad_id);
            flat_labels.extend_from_slice(&sample.labels);
            flat_labels.resize(
                flat_labels.len() + (max_len - sample.labels.len()),
                IGNORE_INDEX,
            );
        }

        let input_ids = Tensor::from_vec(flat_ids, (batch_size, max_len), &Device::Cpu)?;
        let labels = Tensor::from_vec(flat_labels, (batch_size, max_len), &Device::Cpu)?;
        Ok(Batch { input_ids, labels })
    }
}
