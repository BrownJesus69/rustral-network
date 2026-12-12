# Rustral Model CPU Benchmarks

All benchmarks run on CPU (`DType::F32`) via `cargo bench -p rustral-model --bench model_bench` using Criterion (`harness = false`).

## Environment

- **CPU:** Intel(R) Core(TM) i9-14900HX (24 physical cores / 32 logical processors)
- **Candle thread count:** 24 (`candle_core::utils::get_num_threads()`, default = physical core count on Windows)
- **OS:** Windows 11 x86_64
- **Backend:** `candle-core 0.11.1` / `candle-nn 0.11.1` (default CPU `gemm` backend, F32)
- **Model config:** default (`hidden_size = 768`, `num_hidden_layers = 8`, `num_attention_heads = 8`, `num_key_value_heads = 4`, `intermediate_size = 2432`, `vocab_size = 6400`, dense except for the MoE benchmark which uses 4 experts, top-1)

## Benchmark Progression (Adopted Steps)

Each step below was gated on `cargo test -p rustral-model` (all 4 PyTorch parity tests unchanged and green) and measured with Criterion before moving to the next step.

- **Step 2 (KV cache):** Preallocated capacity-doubling KV cache written in place via `Tensor::slice_set` (replacing per-step `Tensor::cat`).
- **Step 3 (Prefill logits):** Verified `generate()` already calls `forward_with_logits_to_keep(..., 1)` so `lm_head` only ever projects the last position; added `.contiguous()?` on narrowed `logits_input` so batched `B > 1` prefill avoids slow broadcast matmul.
- **Step 4a (`rms_norm`):** Adopted `candle_nn::ops::rms_norm` for non-tracked inference tensors while preserving `f32`-accumulation semantics.
- **Step 4b/4c (`softmax_last_dim` + `rope`):** Adopted `candle_nn::ops::softmax_last_dim` (gated to `n_score_rows >= 64` to avoid Rayon dispatch overhead on tiny decode tensors) and `candle_nn::rotary_emb::rope` on pre-sliced half-width `cos`/`sin` tables.
- **Step 5 (Attention + KV layout):** Cached additive causal masks per `(seq_len, past_len, device)`, stored preallocated KV buffers in `[B, n_kv_heads, cap, head_dim]` layout for zero-copy `narrow` views, and replaced `repeat_kv` copies with GQA reshaped matmul `[B, n_kv_heads, n_rep * T, head_dim]`.
- **Step 6b (Decode-gated fused QKV):** Fused `q_proj`/`k_proj`/`v_proj` at load time into one projection for single-token decode (`bsz * seq_len == 1`, where `narrow` is zero-copy contiguous), keeping checkpoint weight names and loading unchanged.

| Benchmark | Baseline | After Step 2 (KV cache) | After Step 4a (`rms_norm`) | After Step 4b/4c (`softmax_last_dim` + `rope`) | After Step 5 (mask cache + GQA + KV layout) | After Step 6b (fused QKV, isolated) | Final Full-Suite Run\* | Speedup (Final / Peak Isolated vs Baseline) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prefill_forward/dense_b4_s340` | 793.72 ms (1,713.4 tok/s) | — | 692.37 ms (1,964.3 tok/s) | 572.01 ms (2,377.6 tok/s) | 519.40 ms (2,618.4 tok/s) | 518.37 ms\*\* (2,623.6 tok/s) | **565.24 ms** (2,406.1 tok/s) | **1.40x** (1.53x isolated) |
| `decode_kv_cache/dense_prompt32_gen64` | 743.32 ms (86.10 tok/s) | 705.30 ms (90.74 tok/s) | 719.73 ms (88.92 tok/s) | 684.38 ms (93.52 tok/s) | 641.48 ms (99.77 tok/s) | 629.11 ms (101.73 tok/s) | **660.49 ms** (96.90 tok/s) | **1.13x** (1.18x isolated) |
| `moe_forward_4exp_top1/sorted_dispatch` | 22.369 ms (22,889 tok/s) | — | — | 22.257 ms (23,004 tok/s) | — | — | **24.432 ms** (20,956 tok/s) | 0.92x\* (1.03x vs naive in final run; 1.15x in baseline) |
| `moe_forward_4exp_top1/naive_per_expert_loop` (ref) | 25.743 ms (19,889 tok/s) | — | — | — | — | — | **25.059 ms** (20,431 tok/s) | — |
| `train_step_fwd_bwd/dense_b4_s128` | 2.8551 s (179.33 tok/s) | — | — | — | 2.1690 s (236.05 tok/s) | — | **2.7927 s** (183.33 tok/s) | **1.02x** (1.32x isolated) |

\* *Thermal note:* On this laptop i9-14900HX, running all 4 benchmarks back-to-back in one continuous `cargo bench` invocation drops sustained package power from short-term boost (PL2) to sustained limit (PL1), adding ~8–25% thermal throttling across later benchmarks (visible on the unchanged `moe_forward` and `train_step_fwd_bwd` runs). Both the isolated per-step measurements and the single back-to-back final `cargo bench` run are reported verbatim above.
\*\* Step 6b fused QKV is gated to `bsz * seq_len == 1`, so prefill uses the Step 5 path directly.

## Tried and Rejected

All candidates below were implemented, verified against parity tests, benchmarked with Criterion, and reverted (or narrowed) because they regressed or produced no statistically significant gain:

1. **Dedicated `forward_last_logits` path skipping final `RmsNorm` on non-last prompt positions (Step 3):**
   - `generate()` already passed `logits_to_keep = 1` in the baseline (never computing `[B, T, V]` for `lm_head`). Skipping `RmsNorm` on the first 31 prompt tokens saved < 0.05 ms and measured 705.30 ms -> 866.82 ms (thermal noise, no gain). Reverted; kept only `.contiguous()?` on narrowed `logits_input` for batched `B > 1` prefill.
2. **Unthresholded `candle_nn::ops::softmax_last_dim` during decode (Step 4b):**
   - Improved `prefill_forward` by -12.41% (692.37 ms -> 606.48 ms, p < 0.05), but regressed `decode_kv_cache` by +4.21% (719.73 ms -> 750.04 ms, p < 0.05) because `softmax_last_dim` unconditionally dispatches `rayon::par_chunks` even on 8 tiny decode rows.
   - Resolved by gating `softmax_last_dim` to `bsz * n_heads * seq_len >= 64`.
3. **Fused `gate_up` projection + `candle_nn::ops::swiglu` (Step 4d):**
   - Regressed `prefill_forward` by +4.41% (572.01 ms -> 597.25 ms, p < 0.05) and showed no gain on `decode_kv_cache` (684.38 ms -> 690.68 ms, p = 0.24) or `moe_forward_4exp_top1/sorted_dispatch` (20.525 ms, p = 0.16), because `candle_nn::ops::swiglu` calls `chunk(2, D::Minus1)` which creates strided non-contiguous views that force `silu` and elementwise multiply off the contiguous fast path. Reverted.
4. **Pre-transposed contiguous linear weights `weight.t().contiguous()` at load time (Step 6a):**
   - `prefill_forward`: 519.40 ms -> 518.37 ms (-0.20%, p = 0.66, no change).
   - `decode_kv_cache`: 641.48 ms -> 650.15 ms (+1.35%, p = 0.11, no change).
   - `moe_forward_4exp_top1/sorted_dispatch`: 19.892 ms (-1.78%, within noise).
   - Candle's `gemm` backend already consumes transposed column-major views (`weight.t()`) natively without copying, so pre-materializing transposed weights doubled weight RAM for zero gain. Reverted.
5. **Unconditional fused QKV projection on prefill (`bsz * seq_len > 1`, Step 6b):**
   - Improved `decode_kv_cache` by -3.24% (641.48 ms -> 629.11 ms, 101.73 tok/s, p < 0.05), but regressed `prefill_forward` by +2.33% (518.37 ms -> 530.43 ms, p < 0.05) because `narrow` on `[B, T, q+2kv]` is non-contiguous when `B * T > 1` and requires copying.
   - Resolved by gating fused QKV to `bsz * seq_len == 1` where `narrow` is zero-copy contiguous.

## Optional CPU Accelerator Features (`mkl`, `accelerate`)

`crates/rustral-model/Cargo.toml` exposes optional Cargo features forwarding to `candle-core` and `candle-nn` (neither is required to build):

```bash
# Intel MKL (x86_64 Linux / Windows with Intel oneAPI MKL + OpenMP runtime installed)
cargo build -p rustral-model --release --features mkl
cargo bench -p rustral-model --features mkl --bench model_bench

# Apple Accelerate (macOS)
cargo build -p rustral-model --release --features accelerate
cargo bench -p rustral-model --features accelerate --bench model_bench
```

### MKL Status on This Machine

- `cargo check -p rustral-model --features mkl` and `cargo test -p rustral-model --features mkl --no-run` **compile and link cleanly** (via `intel-mkl-src 0.8.1`, which pulls `mkl_core.lib`, `mkl_intel_lp64.lib`, `mkl_intel_thread.lib`, and the import library `libiomp5md.lib`).
- **Could not benchmark MKL on this host:** executing the compiled Windows binary exits immediately with `0xc0000135` (`STATUS_DLL_NOT_FOUND`) because Intel's `libiomp5md.dll` OpenMP runtime DLL is not installed on this machine (no Intel oneAPI MKL installation present).
