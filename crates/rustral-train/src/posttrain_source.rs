//! Post-training batch sources (`DpoBatchSource`, `FixedDpoBatchSource`, `PromptBatchSource`,
//! `FixedPromptBatchSource`) and GRPO completion token decoders.

use std::sync::Arc;

use rustral_data::{
    DpoBatch, DpoDataset, DpoLoader, DpoSample, EpochSampler, PromptBatch, PromptDataset,
    PromptLoader, PromptSample, TrainBatch,
};
use rustral_tokenizer::RustralTokenizer;

use crate::batch_source::{batches_count, build_sampler, EpochTrainBatchIter, TrainBatchSource};
use crate::error::{Result, TrainError};

/// Decodes completion token IDs into text passed to [`crate::RewardFn`].
pub trait TokenDecoder: Send + Sync {
    /// Converts generated token IDs into a string for reward scoring.
    fn decode(&self, ids: &[u32]) -> Result<String>;
}

impl TokenDecoder for Arc<RustralTokenizer> {
    fn decode(&self, ids: &[u32]) -> Result<String> {
        Ok(RustralTokenizer::decode(self, ids, true)?)
    }
}

/// Tokenizer-free decoder formatting token IDs as space-separated decimal integers (for toy RL tests).
#[derive(Debug, Default, Clone, Copy)]
pub struct TokenIdDecoder;

impl TokenDecoder for TokenIdDecoder {
    fn decode(&self, ids: &[u32]) -> Result<String> {
        Ok(ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" "))
    }
}

/// [`TrainBatchSource`] backed by [`DpoDataset`].
#[derive(Debug)]
pub struct DpoBatchSource<'a> {
    dataset: &'a DpoDataset,
    batch_size: usize,
    seed: u64,
    shuffle: bool,
    drop_last: bool,
}

impl<'a> DpoBatchSource<'a> {
    /// Creates a DPO batch source.
    pub fn new(
        dataset: &'a DpoDataset,
        batch_size: usize,
        seed: u64,
        shuffle: bool,
        drop_last: bool,
    ) -> Result<Self> {
        if batch_size == 0 {
            return Err(TrainError::InvalidConfig("batch_size must be >= 1".into()));
        }
        Ok(Self {
            dataset,
            batch_size,
            seed,
            shuffle,
            drop_last,
        })
    }
}

struct DpoEpochIter<'a> {
    loader: DpoLoader<'a>,
}

impl EpochTrainBatchIter for DpoEpochIter<'_> {
    fn next_batch(&mut self) -> Option<Result<TrainBatch>> {
        self.loader
            .next()
            .map(|res| res.map(TrainBatch::from).map_err(TrainError::from))
    }

    fn sampler_position(&self) -> usize {
        self.loader.sampler().position()
    }
}

impl TrainBatchSource for DpoBatchSource<'_> {
    fn micro_batches_per_epoch(&self) -> usize {
        batches_count(self.dataset.len(), self.batch_size, self.drop_last)
    }

    fn max_seq_len(&self) -> usize {
        self.dataset.config().max_len
    }

    fn batch_size(&self) -> usize {
        self.batch_size
    }

    fn open_epoch(
        &self,
        epoch: u64,
        sampler_position: usize,
    ) -> Result<Box<dyn EpochTrainBatchIter + '_>> {
        let sampler = build_sampler(
            self.dataset.len(),
            self.batch_size,
            self.seed,
            epoch,
            self.shuffle,
            sampler_position,
        )?;
        Ok(Box::new(DpoEpochIter {
            loader: DpoLoader::new(self.dataset, sampler, self.drop_last),
        }))
    }
}

/// Tokenizer-free in-memory [`TrainBatchSource`] over [`DpoSample`] pairs.
#[derive(Debug, Clone)]
pub struct FixedDpoBatchSource {
    samples: Vec<DpoSample>,
    batch_size: usize,
    max_seq_len: usize,
    seed: u64,
    shuffle: bool,
    drop_last: bool,
}

impl FixedDpoBatchSource {
    /// Creates an in-memory DPO batch source from pre-tokenized preference pairs.
    pub fn new(
        samples: Vec<DpoSample>,
        batch_size: usize,
        seed: u64,
        shuffle: bool,
        drop_last: bool,
    ) -> Result<Self> {
        let first = samples.first().ok_or_else(|| {
            TrainError::InvalidConfig("FixedDpoBatchSource requires at least one sample".into())
        })?;
        if batch_size == 0 {
            return Err(TrainError::InvalidConfig("batch_size must be >= 1".into()));
        }
        Ok(Self {
            max_seq_len: first.x_chosen.len() + 1,
            samples,
            batch_size,
            seed,
            shuffle,
            drop_last,
        })
    }
}

struct FixedDpoEpochIter<'a> {
    samples: &'a [DpoSample],
    sampler: EpochSampler,
    drop_last: bool,
}

impl EpochTrainBatchIter for FixedDpoEpochIter<'_> {
    fn next_batch(&mut self) -> Option<Result<TrainBatch>> {
        let indices = self.sampler.next_batch_indices()?;
        if self.drop_last && indices.len() < self.sampler.batch_size() {
            return None;
        }
        let batch_samples: Vec<DpoSample> = indices
            .into_iter()
            .map(|i| self.samples[i].clone())
            .collect();
        Some(
            DpoBatch::collate(&batch_samples)
                .map(TrainBatch::from)
                .map_err(TrainError::from),
        )
    }

    fn sampler_position(&self) -> usize {
        self.sampler.position()
    }
}

impl TrainBatchSource for FixedDpoBatchSource {
    fn micro_batches_per_epoch(&self) -> usize {
        batches_count(self.samples.len(), self.batch_size, self.drop_last)
    }

    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    fn batch_size(&self) -> usize {
        self.batch_size
    }

    fn open_epoch(
        &self,
        epoch: u64,
        sampler_position: usize,
    ) -> Result<Box<dyn EpochTrainBatchIter + '_>> {
        let sampler = build_sampler(
            self.samples.len(),
            self.batch_size,
            self.seed,
            epoch,
            self.shuffle,
            sampler_position,
        )?;
        Ok(Box::new(FixedDpoEpochIter {
            samples: &self.samples,
            sampler,
            drop_last: self.drop_last,
        }))
    }
}

/// [`TrainBatchSource`] backed by [`PromptDataset`].
#[derive(Debug)]
pub struct PromptBatchSource<'a> {
    dataset: &'a PromptDataset,
    batch_size: usize,
    seed: u64,
    shuffle: bool,
    drop_last: bool,
}

impl<'a> PromptBatchSource<'a> {
    /// Creates a prompt batch source for GRPO/CISPO rollouts.
    pub fn new(
        dataset: &'a PromptDataset,
        batch_size: usize,
        seed: u64,
        shuffle: bool,
        drop_last: bool,
    ) -> Result<Self> {
        if batch_size == 0 {
            return Err(TrainError::InvalidConfig("batch_size must be >= 1".into()));
        }
        Ok(Self {
            dataset,
            batch_size,
            seed,
            shuffle,
            drop_last,
        })
    }
}

struct PromptEpochIter<'a> {
    loader: PromptLoader<'a>,
}

impl EpochTrainBatchIter for PromptEpochIter<'_> {
    fn next_batch(&mut self) -> Option<Result<TrainBatch>> {
        self.loader
            .next()
            .map(|res| res.map(TrainBatch::from).map_err(TrainError::from))
    }

    fn sampler_position(&self) -> usize {
        self.loader.sampler().position()
    }
}

impl TrainBatchSource for PromptBatchSource<'_> {
    fn micro_batches_per_epoch(&self) -> usize {
        batches_count(self.dataset.len(), self.batch_size, self.drop_last)
    }

    fn max_seq_len(&self) -> usize {
        self.dataset.config().max_prompt_len
    }

    fn batch_size(&self) -> usize {
        self.batch_size
    }

    fn open_epoch(
        &self,
        epoch: u64,
        sampler_position: usize,
    ) -> Result<Box<dyn EpochTrainBatchIter + '_>> {
        let sampler = build_sampler(
            self.dataset.len(),
            self.batch_size,
            self.seed,
            epoch,
            self.shuffle,
            sampler_position,
        )?;
        Ok(Box::new(PromptEpochIter {
            loader: PromptLoader::new(self.dataset, sampler, self.drop_last),
        }))
    }
}

/// Tokenizer-free in-memory [`TrainBatchSource`] over [`PromptSample`] items.
#[derive(Debug, Clone)]
pub struct FixedPromptBatchSource {
    prompts: Vec<PromptSample>,
    batch_size: usize,
    max_seq_len: usize,
    seed: u64,
    shuffle: bool,
    drop_last: bool,
}

impl FixedPromptBatchSource {
    /// Creates an in-memory prompt batch source.
    pub fn new(
        prompts: Vec<PromptSample>,
        batch_size: usize,
        seed: u64,
        shuffle: bool,
        drop_last: bool,
    ) -> Result<Self> {
        if prompts.is_empty() {
            return Err(TrainError::InvalidConfig(
                "FixedPromptBatchSource requires at least one prompt".into(),
            ));
        }
        if batch_size == 0 {
            return Err(TrainError::InvalidConfig("batch_size must be >= 1".into()));
        }
        let max_seq_len = prompts
            .iter()
            .map(|p| p.prompt_ids.len())
            .max()
            .unwrap_or(1);
        Ok(Self {
            prompts,
            batch_size,
            max_seq_len,
            seed,
            shuffle,
            drop_last,
        })
    }
}

struct FixedPromptEpochIter<'a> {
    prompts: &'a [PromptSample],
    sampler: EpochSampler,
    drop_last: bool,
}

impl EpochTrainBatchIter for FixedPromptEpochIter<'_> {
    fn next_batch(&mut self) -> Option<Result<TrainBatch>> {
        let indices = self.sampler.next_batch_indices()?;
        if self.drop_last && indices.len() < self.sampler.batch_size() {
            return None;
        }
        let batch = PromptBatch {
            prompts: indices
                .into_iter()
                .map(|i| self.prompts[i].clone())
                .collect(),
        };
        Some(Ok(TrainBatch::from(batch)))
    }

    fn sampler_position(&self) -> usize {
        self.sampler.position()
    }
}

impl TrainBatchSource for FixedPromptBatchSource {
    fn micro_batches_per_epoch(&self) -> usize {
        batches_count(self.prompts.len(), self.batch_size, self.drop_last)
    }

    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    fn batch_size(&self) -> usize {
        self.batch_size
    }

    fn open_epoch(
        &self,
        epoch: u64,
        sampler_position: usize,
    ) -> Result<Box<dyn EpochTrainBatchIter + '_>> {
        let sampler = build_sampler(
            self.prompts.len(),
            self.batch_size,
            self.seed,
            epoch,
            self.shuffle,
            sampler_position,
        )?;
        Ok(Box::new(FixedPromptEpochIter {
            prompts: &self.prompts,
            sampler,
            drop_last: self.drop_last,
        }))
    }
}
