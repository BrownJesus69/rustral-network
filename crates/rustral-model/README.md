# rustral-model

Causal language model crate for Rustral Network, BrownJesus69's Rust LLM toolkit inspired by MiniMind, built on `candle-core` / `candle-nn`. MiniMind supplies the reference architecture and numerical fixtures; Rustral adds its own dispatch, caching and fused-operation implementations. See [design lineage and evidence](../../docs/PROVENANCE.md).

## Public API

- `RustralConfig`, `RopeScaling`, `default_intermediate_size`: JSON-compatible model configuration matching MiniMind (`intermediate_size = ceil(hidden_size * pi / 64) * 64`, optional YaRN RoPE scaling).
- `precompute_freqs_cis`, `apply_rotary_pos_emb`: Rotary Position Embeddings with optional YaRN linear ramp frequency interpolation.
- `RmsNorm`: `f32`-accumulated RMSNorm cast back to the input dtype.
- `Attention`, `KvCache`, `repeat_kv`: Grouped-Query Attention with pre-RoPE QK RMSNorm, offset-aware causal masking, additive `-1e9` padding masks, and per-layer sequence-concatenated KV caching.
- `FeedForward`, `MoeFeedForward`, `Mlp`: SwiGLU dense MLP and sorted-dispatch Mixture-of-Experts MLP with top-1 straight-through router gradients and load-balancing auxiliary loss.
- `RustralModel`, `ModelOutput`: Full transformer causal LM with tied embeddings support, `forward(...)`, and `forward_with_logits_to_keep(...)`.
- `causal_lm_loss`, `IGNORE_INDEX`: Shifted next-token cross-entropy loss ignoring `-100`, returning a graph-connected `0.0` (no `NaN`) when zero valid tokens exist.
- `generate`, `GenerationConfig`: KV-cached autoregressive decoding supporting greedy search, seeded `StdRng` sampling (`temperature`, `top_k`, `top_p`, `repetition_penalty`), and per-sequence EOS early stopping.
- `ModelError`, `Result`: Typed `thiserror` error handling with no `unwrap()`/`expect()` on library paths.

## MoE Dispatch Synchronization Count

`MoeFeedForward::forward` eliminates the upstream per-expert `.any()`/`.nonzero()` host-sync loop (upstream issue #835):

- **Device-to-host syncs per MoE layer:** **at most 1**.
- All `(token, slot)` routing pairs are flattened and sorted once by expert ID via `arg_sort_last_dim`.
- Per-expert token counts are accumulated on-device via `index_add` and transferred to the host in a **single** `to_vec1()` call of length `num_experts`.
- Each active expert (`count > 0`) `narrow`s its contiguous sorted segment, evaluates `index_select`ed tokens, scales by routing weights, and scatters back with `index_add`.

## Features

- Default: CPU backend.
- `cuda`: forwards `candle-core/cuda` and `candle-nn/cuda`.
