//! Epoch batch loaders over [`PretrainDataset`] and [`SftDataset`].

use crate::batch::{Batch, Collator, DpoBatch, PromptBatch};
use crate::dpo::{DpoDataset, PromptDataset};
use crate::error::Result;
use crate::pretrain::PretrainDataset;
use crate::sampler::EpochSampler;
use crate::sft::SftDataset;

/// Iterates over collated [`Batch`] values for a [`PretrainDataset`] epoch.
#[derive(Debug)]
pub struct PretrainLoader<'a> {
    dataset: &'a PretrainDataset,
    sampler: EpochSampler,
    drop_last: bool,
}

impl<'a> PretrainLoader<'a> {
    /// Creates a pretrain batch loader driven by `sampler`.
    pub fn new(dataset: &'a PretrainDataset, sampler: EpochSampler, drop_last: bool) -> Self {
        Self {
            dataset,
            sampler,
            drop_last,
        }
    }

    /// Returns a reference to the underlying [`EpochSampler`].
    pub fn sampler(&self) -> &EpochSampler {
        &self.sampler
    }

    /// Returns a mutable reference to the underlying [`EpochSampler`].
    pub fn sampler_mut(&mut self) -> &mut EpochSampler {
        &mut self.sampler
    }
}

impl Iterator for PretrainLoader<'_> {
    type Item = Result<Batch>;

    fn next(&mut self) -> Option<Self::Item> {
        let batch_indices = self.sampler.next_batch_indices()?;
        if self.drop_last && batch_indices.len() < self.sampler.batch_size() {
            return None;
        }
        let mut samples = Vec::with_capacity(batch_indices.len());
        for idx in batch_indices {
            match self.dataset.get(idx) {
                Ok(sample) => samples.push(sample),
                Err(err) => return Some(Err(err)),
            }
        }
        Some(Collator::collate(&samples))
    }
}

/// Iterates over collated [`Batch`] values for an [`SftDataset`] epoch.
///
/// Samples dropped for having no supervision inside `max_len` are skipped
/// transparently while filling each batch. When the epoch finishes, a single
/// summary warning is printed to stderr if any samples were dropped, truncated,
/// or malformed.
#[derive(Debug)]
pub struct SftLoader<'a> {
    dataset: &'a SftDataset,
    sampler: EpochSampler,
    drop_last: bool,
    warned_this_epoch: bool,
}

impl<'a> SftLoader<'a> {
    /// Creates an SFT batch loader driven by `sampler`.
    pub fn new(dataset: &'a SftDataset, sampler: EpochSampler, drop_last: bool) -> Self {
        Self {
            dataset,
            sampler,
            drop_last,
            warned_this_epoch: false,
        }
    }

    /// Returns a reference to the underlying [`EpochSampler`].
    pub fn sampler(&self) -> &EpochSampler {
        &self.sampler
    }

    /// Returns a mutable reference to the underlying [`EpochSampler`].
    pub fn sampler_mut(&mut self) -> &mut EpochSampler {
        &mut self.sampler
    }

    fn log_epoch_warning_once(&mut self) {
        if self.warned_this_epoch {
            return;
        }
        self.warned_this_epoch = true;
        if let Ok(stats) = self.dataset.stats() {
            if stats.dropped_no_supervision > 0 || stats.truncated > 0 || stats.malformed > 0 {
                eprintln!(
                    "warning: rustral-data SFT epoch {} stats: {stats}",
                    self.sampler.epoch()
                );
            }
        }
    }
}

impl Iterator for SftLoader<'_> {
    type Item = Result<Batch>;

    fn next(&mut self) -> Option<Self::Item> {
        let batch_size = self.sampler.batch_size();
        let epoch = self.sampler.epoch();
        let mut samples = Vec::with_capacity(batch_size);

        while samples.len() < batch_size {
            let Some(idx) = self.sampler.next() else {
                break;
            };
            match self.dataset.get_for_epoch(idx, epoch) {
                Ok(Some(sample)) => samples.push(sample),
                Ok(None) => continue,
                Err(err) => return Some(Err(err)),
            }
        }

        if samples.is_empty() || (self.drop_last && samples.len() < batch_size) {
            self.log_epoch_warning_once();
            return None;
        }
        if self.sampler.remaining().is_empty() {
            self.log_epoch_warning_once();
        }
        Some(Collator::collate(&samples))
    }
}

/// Iterates over collated [`DpoBatch`] values for a [`DpoDataset`] epoch.
///
/// Over-long preference pairs dropped for having zero supervision inside `max_len` are skipped
/// transparently while filling each batch.
#[derive(Debug)]
pub struct DpoLoader<'a> {
    dataset: &'a DpoDataset,
    sampler: EpochSampler,
    drop_last: bool,
    warned_this_epoch: bool,
}

impl<'a> DpoLoader<'a> {
    /// Creates a DPO batch loader driven by `sampler`.
    pub fn new(dataset: &'a DpoDataset, sampler: EpochSampler, drop_last: bool) -> Self {
        Self {
            dataset,
            sampler,
            drop_last,
            warned_this_epoch: false,
        }
    }

    /// Returns a reference to the underlying [`EpochSampler`].
    pub fn sampler(&self) -> &EpochSampler {
        &self.sampler
    }

    fn log_epoch_warning_once(&mut self) {
        if self.warned_this_epoch {
            return;
        }
        self.warned_this_epoch = true;
        if let Ok(stats) = self.dataset.stats() {
            if stats.dropped_no_supervision > 0 || stats.truncated > 0 || stats.malformed > 0 {
                eprintln!(
                    "warning: rustral-data DPO epoch {} stats: {stats}",
                    self.sampler.epoch()
                );
            }
        }
    }
}

impl Iterator for DpoLoader<'_> {
    type Item = Result<DpoBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        let batch_size = self.sampler.batch_size();
        let epoch = self.sampler.epoch();
        let mut samples = Vec::with_capacity(batch_size);

        while samples.len() < batch_size {
            let Some(idx) = self.sampler.next() else {
                break;
            };
            match self.dataset.get_for_epoch(idx, epoch) {
                Ok(Some(sample)) => samples.push(sample),
                Ok(None) => continue,
                Err(err) => return Some(Err(err)),
            }
        }

        if samples.is_empty() || (self.drop_last && samples.len() < batch_size) {
            self.log_epoch_warning_once();
            return None;
        }
        if self.sampler.remaining().is_empty() {
            self.log_epoch_warning_once();
        }
        Some(DpoBatch::collate(&samples))
    }
}

/// Iterates over [`PromptBatch`] values for a [`PromptDataset`] epoch.
#[derive(Debug)]
pub struct PromptLoader<'a> {
    dataset: &'a PromptDataset,
    sampler: EpochSampler,
    drop_last: bool,
}

impl<'a> PromptLoader<'a> {
    /// Creates a prompt batch loader driven by `sampler`.
    pub fn new(dataset: &'a PromptDataset, sampler: EpochSampler, drop_last: bool) -> Self {
        Self {
            dataset,
            sampler,
            drop_last,
        }
    }

    /// Returns a reference to the underlying [`EpochSampler`].
    pub fn sampler(&self) -> &EpochSampler {
        &self.sampler
    }
}

impl Iterator for PromptLoader<'_> {
    type Item = Result<PromptBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        let batch_indices = self.sampler.next_batch_indices()?;
        if self.drop_last && batch_indices.len() < self.sampler.batch_size() {
            return None;
        }
        let epoch = self.sampler.epoch();
        let mut prompts = Vec::with_capacity(batch_indices.len());
        for idx in batch_indices {
            match self.dataset.get_for_epoch(idx, epoch) {
                Ok(sample) => prompts.push(sample),
                Err(err) => return Some(Err(err)),
            }
        }
        Some(Ok(PromptBatch { prompts }))
    }
}
