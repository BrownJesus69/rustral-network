//! Epoch-based batch sources for pretrain, SFT, and synthetic fixed-sequence training.

use rustral_data::{
    Batch, Collator, EpochSampler, PretrainDataset, PretrainLoader, Sample, SftDataset, SftLoader,
    TrainBatch,
};

use crate::error::{Result, TrainError};

/// Iterator over collated micro-batches within a single epoch, exposing exact sampler position.
pub trait EpochBatchIter {
    /// Returns the next micro-batch, or `None` when the epoch is exhausted.
    fn next_batch(&mut self) -> Option<Result<Batch>>;

    /// Exact sample cursor within the current epoch permutation (for deterministic resume).
    fn sampler_position(&self) -> usize;
}

/// Source of training batches across epochs.
pub trait BatchSource {
    /// Estimated or exact number of micro-batches in one full epoch.
    fn micro_batches_per_epoch(&self) -> usize;

    /// Maximum sequence length emitted by this source.
    fn max_seq_len(&self) -> usize;

    /// Micro-batch size (number of sequences per batch).
    fn batch_size(&self) -> usize;

    /// Opens an iterator for `epoch`, resuming at `sampler_position`.
    fn open_epoch(
        &self,
        epoch: u64,
        sampler_position: usize,
    ) -> Result<Box<dyn EpochBatchIter + '_>>;
}

/// Iterator over unified [`TrainBatch`] micro-batches within a single epoch.
pub trait EpochTrainBatchIter {
    /// Returns the next unified micro-batch, or `None` when the epoch is exhausted.
    fn next_batch(&mut self) -> Option<Result<TrainBatch>>;

    /// Exact sample cursor within the current epoch permutation (for deterministic resume).
    fn sampler_position(&self) -> usize;
}

/// Unified source of [`TrainBatch`] micro-batches shared across all trainers in [`crate::TrainLoop`].
pub trait TrainBatchSource {
    /// Estimated or exact number of micro-batches in one full epoch.
    fn micro_batches_per_epoch(&self) -> usize;

    /// Maximum sequence length emitted by this source.
    fn max_seq_len(&self) -> usize;

    /// Micro-batch size (number of sequences or preference pairs per batch).
    fn batch_size(&self) -> usize;

    /// Opens an iterator for `epoch`, resuming at `sampler_position`.
    fn open_epoch(
        &self,
        epoch: u64,
        sampler_position: usize,
    ) -> Result<Box<dyn EpochTrainBatchIter + '_>>;
}

/// Adapter lifting any causal-LM [`BatchSource`] into a [`TrainBatchSource`].
pub struct LmBatchSourceAdapter<'a> {
    inner: &'a dyn BatchSource,
}

impl<'a> LmBatchSourceAdapter<'a> {
    /// Wraps an existing [`BatchSource`] so it yields [`TrainBatch::Lm`].
    pub fn new(inner: &'a dyn BatchSource) -> Self {
        Self { inner }
    }
}

struct LmEpochIterAdapter<'a> {
    inner: Box<dyn EpochBatchIter + 'a>,
}

impl EpochTrainBatchIter for LmEpochIterAdapter<'_> {
    fn next_batch(&mut self) -> Option<Result<TrainBatch>> {
        self.inner.next_batch().map(|res| res.map(TrainBatch::from))
    }

    fn sampler_position(&self) -> usize {
        self.inner.sampler_position()
    }
}

impl TrainBatchSource for LmBatchSourceAdapter<'_> {
    fn micro_batches_per_epoch(&self) -> usize {
        self.inner.micro_batches_per_epoch()
    }

    fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len()
    }

    fn batch_size(&self) -> usize {
        self.inner.batch_size()
    }

    fn open_epoch(
        &self,
        epoch: u64,
        sampler_position: usize,
    ) -> Result<Box<dyn EpochTrainBatchIter + '_>> {
        let iter = self.inner.open_epoch(epoch, sampler_position)?;
        Ok(Box::new(LmEpochIterAdapter { inner: iter }))
    }
}

pub(crate) fn build_sampler(
    dataset_len: usize,
    batch_size: usize,
    seed: u64,
    epoch: u64,
    shuffle: bool,
    sampler_position: usize,
) -> Result<EpochSampler> {
    let mut sampler = EpochSampler::new(dataset_len, batch_size, seed, epoch, shuffle)?;
    for _ in 0..sampler_position {
        if sampler.next().is_none() {
            break;
        }
    }
    Ok(sampler)
}

pub(crate) fn batches_count(dataset_len: usize, batch_size: usize, drop_last: bool) -> usize {
    if batch_size == 0 {
        return 0;
    }
    if drop_last {
        dataset_len / batch_size
    } else {
        dataset_len.div_ceil(batch_size)
    }
}

/// [`BatchSource`] backed by [`PretrainDataset`].
#[derive(Debug)]
pub struct PretrainBatchSource<'a> {
    dataset: &'a PretrainDataset,
    batch_size: usize,
    seed: u64,
    shuffle: bool,
    drop_last: bool,
}

impl<'a> PretrainBatchSource<'a> {
    /// Creates a pretrain batch source.
    pub fn new(
        dataset: &'a PretrainDataset,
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

struct PretrainEpochIter<'a> {
    loader: PretrainLoader<'a>,
}

impl EpochBatchIter for PretrainEpochIter<'_> {
    fn next_batch(&mut self) -> Option<Result<Batch>> {
        self.loader.next().map(|res| res.map_err(TrainError::from))
    }

    fn sampler_position(&self) -> usize {
        self.loader.sampler().position()
    }
}

impl BatchSource for PretrainBatchSource<'_> {
    fn micro_batches_per_epoch(&self) -> usize {
        batches_count(self.dataset.len(), self.batch_size, self.drop_last)
    }

    fn max_seq_len(&self) -> usize {
        self.dataset.max_len()
    }

    fn batch_size(&self) -> usize {
        self.batch_size
    }

    fn open_epoch(
        &self,
        epoch: u64,
        sampler_position: usize,
    ) -> Result<Box<dyn EpochBatchIter + '_>> {
        let sampler = build_sampler(
            self.dataset.len(),
            self.batch_size,
            self.seed,
            epoch,
            self.shuffle,
            sampler_position,
        )?;
        Ok(Box::new(PretrainEpochIter {
            loader: PretrainLoader::new(self.dataset, sampler, self.drop_last),
        }))
    }
}

/// [`BatchSource`] backed by [`SftDataset`].
#[derive(Debug)]
pub struct SftBatchSource<'a> {
    dataset: &'a SftDataset,
    batch_size: usize,
    seed: u64,
    shuffle: bool,
    drop_last: bool,
}

impl<'a> SftBatchSource<'a> {
    /// Creates an SFT batch source.
    pub fn new(
        dataset: &'a SftDataset,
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

struct SftEpochIter<'a> {
    loader: SftLoader<'a>,
}

impl EpochBatchIter for SftEpochIter<'_> {
    fn next_batch(&mut self) -> Option<Result<Batch>> {
        self.loader.next().map(|res| res.map_err(TrainError::from))
    }

    fn sampler_position(&self) -> usize {
        self.loader.sampler().position()
    }
}

impl BatchSource for SftBatchSource<'_> {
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
    ) -> Result<Box<dyn EpochBatchIter + '_>> {
        let sampler = build_sampler(
            self.dataset.len(),
            self.batch_size,
            self.seed,
            epoch,
            self.shuffle,
            sampler_position,
        )?;
        Ok(Box::new(SftEpochIter {
            loader: SftLoader::new(self.dataset, sampler, self.drop_last),
        }))
    }
}

/// Tokenizer-free in-memory [`BatchSource`] over fixed [`Sample`] sequences (used for synthetic
/// training, overfit tests, and exact resume tests).
#[derive(Debug, Clone)]
pub struct FixedBatchSource {
    samples: Vec<Sample>,
    batch_size: usize,
    max_seq_len: usize,
    seed: u64,
    shuffle: bool,
    drop_last: bool,
}

impl FixedBatchSource {
    /// Creates an in-memory batch source from pre-tokenized `samples`.
    pub fn new(
        samples: Vec<Sample>,
        batch_size: usize,
        seed: u64,
        shuffle: bool,
        drop_last: bool,
    ) -> Result<Self> {
        let first = samples.first().ok_or_else(|| {
            TrainError::InvalidConfig("FixedBatchSource requires at least one sample".into())
        })?;
        if batch_size == 0 {
            return Err(TrainError::InvalidConfig("batch_size must be >= 1".into()));
        }
        let max_seq_len = first.input_ids.len();
        Ok(Self {
            samples,
            batch_size,
            max_seq_len,
            seed,
            shuffle,
            drop_last,
        })
    }
}

struct FixedEpochIter<'a> {
    samples: &'a [Sample],
    sampler: EpochSampler,
    drop_last: bool,
}

impl EpochBatchIter for FixedEpochIter<'_> {
    fn next_batch(&mut self) -> Option<Result<Batch>> {
        let indices = self.sampler.next_batch_indices()?;
        if self.drop_last && indices.len() < self.sampler.batch_size() {
            return None;
        }
        let batch_samples: Vec<Sample> = indices
            .into_iter()
            .map(|i| self.samples[i].clone())
            .collect();
        Some(Collator::collate(&batch_samples).map_err(TrainError::from))
    }

    fn sampler_position(&self) -> usize {
        self.sampler.position()
    }
}

impl BatchSource for FixedBatchSource {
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
    ) -> Result<Box<dyn EpochBatchIter + '_>> {
        let sampler = build_sampler(
            self.samples.len(),
            self.batch_size,
            self.seed,
            epoch,
            self.shuffle,
            sampler_position,
        )?;
        Ok(Box::new(FixedEpochIter {
            samples: &self.samples,
            sampler,
            drop_last: self.drop_last,
        }))
    }
}
