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

---

# GPU Training Benchmarks (CUDA)

All GPU runs below were measured on the same machine:

- **GPU:** NVIDIA GeForce RTX 4080 Laptop GPU (12 GB VRAM)
- **Toolkit / Build:** CUDA 13.4 (`CUDA_COMPUTE_CAP=89`), Windows 11 x86_64, `cargo build --release -p rustral-cli --features cuda` via `scripts/cuda-env.bat`
- **64M Model config:** default (`hidden_size = 768`, `num_hidden_layers = 8`, `num_attention_heads = 8`, `num_key_value_heads = 4`, `head_dim = 96`, `intermediate_size = 2432`, `vocab_size = 6400`, dense, 63.91M params), `max_seq_len = 340`, `accum_steps = 8` (default pretrain; 21,760 tokens/opt step at `batch_size = 8`), dataset `D:\Coding\_scratch\e2e\corpus.jsonl`, tokenizer `fixtures`.

## Baseline Profile Breakdown (Before Optimizations)

Measured with `--profile` (synchronizing CUDA around each phase; averages over steady-state steps 11–20):

### Per-Phase Breakdown (8 micro-batches / optimizer step, `batch_size = 8`, `seq = 340`)

| Phase | Baseline `f32` b8 (ms/step) | `f32` share | Baseline `bf16` (pure-bf16 weights) b8 (ms/step) | `bf16` share |
| --- | ---: | ---: | ---: | ---: |
| `data` (load + collate) | 18.13 | 0.9% | 18.23 | 1.0% |
| `h2d` (host → GPU) | 0.50 | 0.0% | 0.55 | 0.0% |
| `fwd` (forward) | 500.71 | 24.5% | 496.29 | 25.9% |
| `loss` (CE loss) | 62.01 | 3.0% | 78.54 | 4.1% |
| **`bwd` (backward + grad accum)** | **1,427.49** | **70.0%** | **1,281.15** | **67.0%** |
| `clip` (global L2 norm + clip) | 7.25 | 0.4% | 8.53 | 0.4% |
| `opt` (AdamW step) | 24.23 | 1.2% | 29.25 | 1.5% |
| **Total** | **2,040.33** (~9.82k tok/s) | **100.0%** | **1,912.55** (~10.60k tok/s) | **100.0%** |

### Single-Step Forward Per-Op Breakdown (`profile_ops`, step 2, 1 micro-batch, `batch_size = 8`, `seq = 340`)

| Sub-block (summed across 8 layers) | Baseline `f32` b8 (ms) | `f32` share | Baseline `bf16` b8 (ms) | `bf16` share |
| --- | ---: | ---: | ---: | ---: |
| `embed` | 1.03 | 0.9% | 0.11 | 0.1% |
| `norms` (`input` + `post` + `final`) | 12.43 (5.14 + 7.05 + 0.24) | 10.4% | 21.54 (9.90 + 10.52 + 1.13) | 19.4% |
| `attn: qkv` | 7.04 | 5.9% | 3.70 | 3.3% |
| `attn: qknorm+rope` | 22.07 | 18.5% | 27.34 | 24.6% |
| `attn: sdpa` (scores + mask + softmax + PV) | 39.58 | 33.1% | 38.51 | 34.6% |
| `attn: oproj` | 5.09 | 4.3% | 4.21 | 3.8% |
| `mlp` (SwiGLU) | 28.68 | 24.0% | 14.57 | 13.1% |
| `lm_head` | 3.51 | 2.9% | 1.34 | 1.2% |
| **Total forward (with per-op syncs)** | **119.44** | **100.0%** | **111.32** | **100.0%** |

**Dominant bottleneck:**
1. At the step level, **`backward` dominates at 67.0–70.0%** of total step wall time (2.6–2.85x forward time), with `forward` second at 24.5–25.9% and `loss` third at 3.0–4.1%.
2. Inside the model, **non-matmul elementwise/reduction ops dominate**: in `bf16`, while Tensor Core GEMMs (`qkv`, `oproj`, `mlp`, `lm_head`) sped up ~2x (down to 23.8 ms combined), decomposed `sdpa` (38.5 ms, 34.6%), decomposed `qknorm+rope` (27.3 ms, 24.6%), and decomposed `norms` (21.5 ms, 19.4%) grew slower due to per-op `bf16 ↔ f32` casts and account for **78.5%** of forward time — and inflate the autograd tape with dozens of `[B, H, T, T]` and `[B, T, H]` f32 intermediates that drive both backward time and the batch-16 VRAM OOM.

## After optimizations (true mixed precision + query-chunked attention) - measured 2026-12-12

64M model, seq 340, `--accum-steps 1`, 40 steps, steady-state tok/s from the training log (laptop GPU, so +-10% run-to-run noise):

| dtype | batch | `--attn-chunk` | tok/s | notes |
| --- | ---: | ---: | ---: | --- |
| f32 | 8 | 0 (off) | ~10.0k | baseline |
| f32 | 8 | 128 | ~11.4k | +14%, loss identical to 4 decimals |
| bf16 mixed (f32 master weights) | 8 | 0 | ~11.8k | baseline (before: pure-bf16 weights, ~11.6k) |
| bf16 mixed | 8 | 128 | ~15.0k | +27% |
| bf16 mixed | 12 | 128 | ~15-17k | |
| bf16 mixed | 16 | 128 | ~15-17k | **fits now**; before this work batch 16 collapsed to <0.5k tok/s (VRAM cliff) |
| bf16 mixed | 24 | 128 | ~4-7k | VRAM cliff again |

Overall: best sustained throughput went from ~11.6k to ~16-17k tok/s (about 1.4x) and batch 16 became usable. The loss with chunked attention matches the non-chunked run to 4 decimals (e.g. 6.2773 at step 10, f32).

**What the profile says is still slow:** backward is ~70% of a step, and in bf16 the decomposed elementwise ops (RMSNorm, QK-norm + RoPE, softmax) dominate the forward pass, not the matmuls. Fused kernels with backward (RMSNorm, RoPE, flash-style attention) are the next real gain; candle's fused RMSNorm/RoPE ops only have forward kernels, so training uses the decomposed versions.

**Not done / rejected:** activation checkpointing and `candle-flash-attn` were planned for a follow-up (08b) and have not been attempted. The Gemini (`agy`) job that did most of this ran out of quota mid-way; the final tolerance fix, benchmark sweep and docs were finished by hand.
