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

/// A single shifted preference pair sample for Direct Preference Optimization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DpoSample {
    /// Chosen input token IDs of length `T = max_len - 1`.
    pub x_chosen: Vec<i64>,
    /// Chosen target token IDs of length `T`.
    pub y_chosen: Vec<i64>,
    /// Chosen response supervision mask (`1` for assistant response tokens, `0` otherwise).
    pub mask_chosen: Vec<u8>,
    /// Rejected input token IDs of length `T`.
    pub x_rejected: Vec<i64>,
    /// Rejected target token IDs of length `T`.
    pub y_rejected: Vec<i64>,
    /// Rejected response supervision mask (`1` for assistant response tokens, `0` otherwise).
    pub mask_rejected: Vec<u8>,
}

/// A single prompt sample for RL / GRPO rollouts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptSample {
    /// Rendered prompt text passed to reward functions.
    pub prompt_text: String,
    /// Encoded prompt token IDs (non-empty).
    pub prompt_ids: Vec<u32>,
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

/// Collated preference-pair batch of CPU tensors for DPO training.
#[derive(Debug)]
pub struct DpoBatch {
    /// Chosen input IDs `[B, T]` (`I64`).
    pub x_chosen: Tensor,
    /// Chosen target IDs `[B, T]` (`I64`).
    pub y_chosen: Tensor,
    /// Chosen response mask `[B, T]` (`F32`, values `0.0` or `1.0`).
    pub mask_chosen: Tensor,
    /// Rejected input IDs `[B, T]` (`I64`).
    pub x_rejected: Tensor,
    /// Rejected target IDs `[B, T]` (`I64`).
    pub y_rejected: Tensor,
    /// Rejected response mask `[B, T]` (`F32`, values `0.0` or `1.0`).
    pub mask_rejected: Tensor,
}

impl DpoBatch {
    /// Returns `(batch_size, seq_len)` for one side of the preference pair.
    pub fn dims(&self) -> Result<(usize, usize)> {
        Ok(self.x_chosen.dims2()?)
    }

    /// Collates fixed-length [`DpoSample`] slices into a [`DpoBatch`] on CPU.
    pub fn collate(samples: &[DpoSample]) -> Result<Self> {
        let first = samples.first().ok_or(DataError::EmptyBatch)?;
        let seq_len = first.x_chosen.len();
        let bsz = samples.len();

        let mut x_c = Vec::with_capacity(bsz * seq_len);
        let mut y_c = Vec::with_capacity(bsz * seq_len);
        let mut m_c = Vec::with_capacity(bsz * seq_len);
        let mut x_r = Vec::with_capacity(bsz * seq_len);
        let mut y_r = Vec::with_capacity(bsz * seq_len);
        let mut m_r = Vec::with_capacity(bsz * seq_len);

        for s in samples {
            for len in [
                s.x_chosen.len(),
                s.y_chosen.len(),
                s.mask_chosen.len(),
                s.x_rejected.len(),
                s.y_rejected.len(),
                s.mask_rejected.len(),
            ] {
                if len != seq_len {
                    return Err(DataError::MismatchedSequenceLength {
                        expected: seq_len,
                        actual: len,
                    });
                }
            }
            x_c.extend_from_slice(&s.x_chosen);
            y_c.extend_from_slice(&s.y_chosen);
            m_c.extend(s.mask_chosen.iter().map(|&v| f32::from(v)));
            x_r.extend_from_slice(&s.x_rejected);
            y_r.extend_from_slice(&s.y_rejected);
            m_r.extend(s.mask_rejected.iter().map(|&v| f32::from(v)));
        }

        let dev = &Device::Cpu;
        Ok(Self {
            x_chosen: Tensor::from_vec(x_c, (bsz, seq_len), dev)?,
            y_chosen: Tensor::from_vec(y_c, (bsz, seq_len), dev)?,
            mask_chosen: Tensor::from_vec(m_c, (bsz, seq_len), dev)?,
            x_rejected: Tensor::from_vec(x_r, (bsz, seq_len), dev)?,
            y_rejected: Tensor::from_vec(y_r, (bsz, seq_len), dev)?,
            mask_rejected: Tensor::from_vec(m_r, (bsz, seq_len), dev)?,
        })
    }
}

/// Batch of variable-length prompts for GRPO/CISPO rollouts.
#[derive(Debug, Clone)]
pub struct PromptBatch {
    /// Prompt samples in this micro-batch.
    pub prompts: Vec<PromptSample>,
}

/// Unified batch enum spanning causal-LM, DPO preference-pair, and RL prompt batches.
#[derive(Debug)]
pub enum TrainBatch {
    /// Standard causal-LM `(input_ids, labels)` batch used by pretrain, SFT, LoRA, and distillation.
    Lm(Batch),
    /// Preference-pair batch used by DPO.
    Dpo(DpoBatch),
    /// Prompt batch used by GRPO / CISPO rollouts.
    Prompts(PromptBatch),
}

impl From<Batch> for TrainBatch {
    fn from(batch: Batch) -> Self {
        Self::Lm(batch)
    }
}

impl From<DpoBatch> for TrainBatch {
    fn from(batch: DpoBatch) -> Self {
        Self::Dpo(batch)
    }
}

impl From<PromptBatch> for TrainBatch {
    fn from(batch: PromptBatch) -> Self {
        Self::Prompts(batch)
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
