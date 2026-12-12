//! Cached causal attention mask construction.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use candle_core::{Device, DeviceLocation, Tensor};

use crate::error::Result;

type CausalMaskKey = (usize, usize, DeviceLocation);

const MAX_CACHED_CAUSAL_MASKS: usize = 64;

/// Returns a cached `[1, 1, seq_len, total_len]` additive causal mask (`0.0` / `-inf`) for
/// `(seq_len, past_len, device)`, building and caching it on first use.
pub(crate) fn cached_causal_mask(
    seq_len: usize,
    total_len: usize,
    past_len: usize,
    device: &Device,
) -> Result<Tensor> {
    static CACHE: OnceLock<Mutex<HashMap<CausalMaskKey, Tensor>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (seq_len, past_len, device.location());

    if let Ok(guard) = cache.lock() {
        if let Some(mask) = guard.get(&key) {
            return Ok(mask.clone());
        }
    }

    let mask = build_causal_mask(seq_len, total_len, past_len, device)?;
    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= MAX_CACHED_CAUSAL_MASKS {
            guard.clear();
        }
        guard.insert(key, mask.clone());
    }
    Ok(mask)
}

fn build_causal_mask(
    seq_len: usize,
    total_len: usize,
    past_len: usize,
    device: &Device,
) -> Result<Tensor> {
    let mut data = vec![0.0_f32; seq_len * total_len];
    for q_idx in 0..seq_len {
        let max_key = past_len + q_idx;
        let row_offset = q_idx * total_len;
        for k_idx in (max_key + 1)..total_len {
            data[row_offset + k_idx] = f32::NEG_INFINITY;
        }
    }
    Ok(Tensor::from_vec(data, (1, 1, seq_len, total_len), device)?)
}
