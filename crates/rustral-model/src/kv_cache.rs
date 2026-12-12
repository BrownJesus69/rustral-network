//! Preallocated capacity-doubling KV cache backed by in-place `Tensor::slice_set`.
//!
//! Internally stores buffers in `[B, n_kv_heads, cap, head_dim]` layout so attention can
//! run zero-copy GQA matmuls against `narrow(2, 0, len)` views while exposing the public
//! `[B, T_past, n_kv_heads, head_dim]` view via zero-copy `transpose(1, 2)`.

use candle_core::{Tensor, TensorId};

use crate::error::{ModelError, Result};

const MIN_KV_CACHE_CAPACITY: usize = 8;

#[derive(Debug, Clone)]
struct KvBuffer {
    /// `[B, n_kv_heads, cap, head_dim]`, contiguous.
    k: Tensor,
    /// `[B, n_kv_heads, cap, head_dim]`, contiguous.
    v: Tensor,
    view_k_id: TensorId,
    view_v_id: TensorId,
    len: usize,
    cap: usize,
}

fn next_kv_capacity(current_cap: usize, needed: usize) -> usize {
    let mut cap = current_cap.max(MIN_KV_CACHE_CAPACITY);
    while cap < needed {
        cap = match cap.checked_mul(2) {
            Some(doubled) => doubled,
            None => return needed,
        };
    }
    cap
}

/// Per-layer key/value cache holding `(k, v)` tensors of shape `[B, T_past, n_kv_heads, head_dim]`.
///
/// Internally preallocates capacity-doubling buffers and appends new steps in place via
/// [`Tensor::slice_set`] to avoid quadratic `Tensor::cat` copying during autoregressive decoding.
#[derive(Debug, Clone)]
pub struct KvCache {
    layers: Vec<Option<(Tensor, Tensor)>>,
    buffers: Vec<Option<KvBuffer>>,
}

impl KvCache {
    /// Creates an empty KV cache for `num_layers` transformer blocks.
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: vec![None; num_layers],
            buffers: vec![None; num_layers],
        }
    }

    /// Returns the number of cached sequence positions (0 if empty).
    pub fn seq_len(&self) -> Result<usize> {
        match self.layers.first().and_then(|slot| slot.as_ref()) {
            Some((k, _)) => Ok(k.dim(1)?),
            None => Ok(0),
        }
    }

    /// Returns the currently allocated sequence capacity of the first layer (0 if empty).
    pub fn capacity(&self) -> usize {
        self.buffers
            .first()
            .and_then(|slot| slot.as_ref())
            .map_or(0, |buf| buf.cap)
    }

    /// Returns the number of layer slots in this cache.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Returns an immutable slice of per-layer cache entries (`[B, T_past, n_kv_heads, head_dim]`).
    pub fn layers(&self) -> &[Option<(Tensor, Tensor)>] {
        &self.layers
    }

    /// Returns a mutable slice of per-layer cache entries (`[B, T_past, n_kv_heads, head_dim]`).
    pub fn layers_mut(&mut self) -> &mut [Option<(Tensor, Tensor)>] {
        &mut self.layers
    }

    /// Clears all cached key/value tensors while retaining layer slot count.
    pub fn clear(&mut self) {
        for slot in &mut self.layers {
            *slot = None;
        }
        for buf in &mut self.buffers {
            *buf = None;
        }
    }

    /// Appends new `(k, v)` tensors in `[B, n_kv_heads, T_new, head_dim]` layout to `layer_idx`,
    /// returning `(full_k_bhtd, full_v_bhtd, past_len)` without copying past positions.
    pub(crate) fn append_layer_bhtd(
        &mut self,
        layer_idx: usize,
        k_bhtd: &Tensor,
        v_bhtd: &Tensor,
    ) -> Result<(Tensor, Tensor, usize)> {
        if layer_idx >= self.layers.len() {
            return Err(ModelError::InvalidInput(format!(
                "layer_idx {layer_idx} out of bounds for KvCache with {} layers",
                self.layers.len()
            )));
        }

        let k_c = k_bhtd.contiguous()?;
        let v_c = v_bhtd.contiguous()?;
        let (bsz, n_kv_heads, seq_len, head_dim) = k_c.dims4()?;
        let dtype = k_c.dtype();
        let device = k_c.device();

        self.sync_external_mutation(layer_idx, bsz, n_kv_heads, seq_len, head_dim)?;

        let past_len = match self.buffers[layer_idx].as_mut() {
            Some(buf) => {
                let (buf_b, buf_h, _, buf_d) = buf.k.dims4()?;
                if buf_b != bsz || buf_h != n_kv_heads || buf_d != head_dim {
                    return Err(ModelError::InvalidShape {
                        expected: format!("[{buf_b}, {buf_h}, *, {buf_d}]"),
                        actual: format!("[{bsz}, {n_kv_heads}, {seq_len}, {head_dim}]"),
                    });
                }
                let old_len = buf.len;
                let new_len = old_len + seq_len;
                if new_len > buf.cap {
                    let new_cap = next_kv_capacity(buf.cap, new_len);
                    let new_k = Tensor::zeros((bsz, n_kv_heads, new_cap, head_dim), dtype, device)?;
                    let new_v = Tensor::zeros((bsz, n_kv_heads, new_cap, head_dim), dtype, device)?;
                    if old_len > 0 {
                        let old_k = buf.k.narrow(2, 0, old_len)?.contiguous()?;
                        let old_v = buf.v.narrow(2, 0, old_len)?.contiguous()?;
                        new_k.slice_set(&old_k, 2, 0)?;
                        new_v.slice_set(&old_v, 2, 0)?;
                    }
                    new_k.slice_set(&k_c, 2, old_len)?;
                    new_v.slice_set(&v_c, 2, old_len)?;
                    buf.k = new_k;
                    buf.v = new_v;
                    buf.cap = new_cap;
                } else {
                    buf.k.slice_set(&k_c, 2, old_len)?;
                    buf.v.slice_set(&v_c, 2, old_len)?;
                }
                buf.len = new_len;
                old_len
            }
            None => {
                let cap = next_kv_capacity(0, seq_len);
                let k_buf = Tensor::zeros((bsz, n_kv_heads, cap, head_dim), dtype, device)?;
                let v_buf = Tensor::zeros((bsz, n_kv_heads, cap, head_dim), dtype, device)?;
                k_buf.slice_set(&k_c, 2, 0)?;
                v_buf.slice_set(&v_c, 2, 0)?;
                let k_bhtd_view = k_buf.narrow(2, 0, seq_len)?;
                let v_bhtd_view = v_buf.narrow(2, 0, seq_len)?;
                let k_pub = k_bhtd_view.transpose(1, 2)?;
                let v_pub = v_bhtd_view.transpose(1, 2)?;
                self.buffers[layer_idx] = Some(KvBuffer {
                    view_k_id: k_pub.id(),
                    view_v_id: v_pub.id(),
                    k: k_buf,
                    v: v_buf,
                    len: seq_len,
                    cap,
                });
                self.layers[layer_idx] = Some((k_pub, v_pub));
                return Ok((k_bhtd_view, v_bhtd_view, 0));
            }
        };

        let Some(buf) = self.buffers[layer_idx].as_mut() else {
            return Err(ModelError::InvalidInput(
                "KV cache buffer missing after append".to_string(),
            ));
        };
        let k_bhtd_view = buf.k.narrow(2, 0, buf.len)?;
        let v_bhtd_view = buf.v.narrow(2, 0, buf.len)?;
        let k_pub = k_bhtd_view.transpose(1, 2)?;
        let v_pub = v_bhtd_view.transpose(1, 2)?;
        buf.view_k_id = k_pub.id();
        buf.view_v_id = v_pub.id();
        self.layers[layer_idx] = Some((k_pub, v_pub));
        Ok((k_bhtd_view, v_bhtd_view, past_len))
    }

    /// Fallback slot-based cache update for callers invoking [`crate::Attention::forward`] directly
    /// with a raw `&mut Option<(Tensor, Tensor)>`.
    pub(crate) fn append_slot(
        slot: &mut Option<(Tensor, Tensor)>,
        xk_bhtd: &Tensor,
        xv_bhtd: &Tensor,
    ) -> Result<(Tensor, Tensor, usize)> {
        let mut k_bthd = xk_bhtd.transpose(1, 2)?;
        let mut v_bthd = xv_bhtd.transpose(1, 2)?;
        let past_len = if let Some((past_k, past_v)) = slot.as_ref() {
            let p_len = past_k.dim(1)?;
            k_bthd = Tensor::cat(&[past_k, &k_bthd], 1)?;
            v_bthd = Tensor::cat(&[past_v, &v_bthd], 1)?;
            p_len
        } else {
            0
        };
        *slot = Some((k_bthd.clone(), v_bthd.clone()));
        Ok((
            k_bthd.transpose(1, 2)?.contiguous()?,
            v_bthd.transpose(1, 2)?.contiguous()?,
            past_len,
        ))
    }

    fn sync_external_mutation(
        &mut self,
        layer_idx: usize,
        bsz: usize,
        n_kv_heads: usize,
        seq_len: usize,
        head_dim: usize,
    ) -> Result<()> {
        let buffer_valid = match (&self.layers[layer_idx], &self.buffers[layer_idx]) {
            (Some((lk, lv)), Some(buf)) => {
                lk.id() == buf.view_k_id && lv.id() == buf.view_v_id && lk.dim(1)? == buf.len
            }
            (None, None) => true,
            _ => false,
        };
        if buffer_valid {
            return Ok(());
        }
        self.buffers[layer_idx] = None;
        if let Some((lk, lv)) = self.layers[layer_idx].clone() {
            let old_len = lk.dim(1)?;
            let cap = next_kv_capacity(0, old_len + seq_len);
            let dtype = lk.dtype();
            let device = lk.device();
            let k_buf = Tensor::zeros((bsz, n_kv_heads, cap, head_dim), dtype, device)?;
            let v_buf = Tensor::zeros((bsz, n_kv_heads, cap, head_dim), dtype, device)?;
            if old_len > 0 {
                k_buf.slice_set(&lk.transpose(1, 2)?.contiguous()?, 2, 0)?;
                v_buf.slice_set(&lv.transpose(1, 2)?.contiguous()?, 2, 0)?;
            }
            let k_pub = k_buf.narrow(2, 0, old_len)?.transpose(1, 2)?;
            let v_pub = v_buf.narrow(2, 0, old_len)?.transpose(1, 2)?;
            self.buffers[layer_idx] = Some(KvBuffer {
                view_k_id: k_pub.id(),
                view_v_id: v_pub.id(),
                k: k_buf,
                v: v_buf,
                len: old_len,
                cap,
            });
            self.layers[layer_idx] = Some((k_pub, v_pub));
        }
        Ok(())
    }
}
