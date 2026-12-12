//! Deterministic epoch index shuffling and batch-level resume support.

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;

use crate::error::{DataError, Result};

/// Deterministic shuffling sampler for a single epoch with `skip_batches` resume.
#[derive(Debug, Clone)]
pub struct EpochSampler {
    indices: Vec<usize>,
    batch_size: usize,
    cursor: usize,
    epoch: u64,
}

impl EpochSampler {
    /// Creates a sampler over `0..dataset_len` for the given `seed` and `epoch`.
    pub fn new(
        dataset_len: usize,
        batch_size: usize,
        seed: u64,
        epoch: u64,
        shuffle: bool,
    ) -> Result<Self> {
        if batch_size == 0 {
            return Err(DataError::InvalidConfig(
                "batch_size must be at least 1".to_owned(),
            ));
        }
        let mut indices: Vec<usize> = (0..dataset_len).collect();
        if shuffle {
            let mut rng = StdRng::seed_from_u64(mix_seed(seed, epoch, 0));
            indices.shuffle(&mut rng);
        }
        Ok(Self {
            indices,
            batch_size,
            cursor: 0,
            epoch,
        })
    }

    /// Advances the cursor past `n` batches (`n * batch_size` sample slots) for resume.
    pub fn skip_batches(&mut self, n: usize) -> &mut Self {
        let skip_samples = n.saturating_mul(self.batch_size);
        self.cursor = self
            .cursor
            .saturating_add(skip_samples)
            .min(self.indices.len());
        self
    }

    /// Returns the full epoch permutation of dataset indices.
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }

    /// Returns the slice of indices not yet yielded.
    pub fn remaining(&self) -> &[usize] {
        &self.indices[self.cursor..]
    }

    /// Returns the current sample cursor within the epoch.
    pub fn position(&self) -> usize {
        self.cursor
    }

    /// Returns the configured batch size.
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Returns the epoch index this sampler was created for.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Yields the next batch of up to `batch_size` dataset indices.
    pub fn next_batch_indices(&mut self) -> Option<Vec<usize>> {
        if self.cursor >= self.indices.len() {
            return None;
        }
        let end = (self.cursor + self.batch_size).min(self.indices.len());
        let batch = self.indices[self.cursor..end].to_vec();
        self.cursor = end;
        Some(batch)
    }
}

impl Iterator for EpochSampler {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        let idx = *self.indices.get(self.cursor)?;
        self.cursor += 1;
        Some(idx)
    }
}

/// Deterministic 64-bit SplitMix64 seed mixer for `(seed, epoch, index)`.
pub(crate) fn mix_seed(seed: u64, epoch: u64, index: u64) -> u64 {
    let mut z = seed
        .wrapping_add(epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(index.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
