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

The figures above are historical measurements before the differentiable fused kernels. Current 08b measurements and limits follow.

## Differentiable fused kernels and checkpointing (08b, measured 2026-12-12)

The retained implementation fuses RMSNorm, QK-norm plus rotate-half RoPE/layout conversion, SwiGLU, and shifted causal cross-entropy, including backward kernels. It compiles embedded CUDA source with NVRTC once per process. `--fused-ops on|off` defaults to on for CUDA; `--grad-checkpoint` is optional and off by default. CPU execution retains the reference operations.

### Method and full final matrix

Same RTX 4080 Laptop 12 GB, Windows 11/WDDM, CUDA 13.4, release build through `scripts/cuda-env.bat`. Dense 63,912,192-parameter model: hidden 768, 8 layers, 8 Q heads / 4 KV heads, head width 96, intermediate 2432, vocabulary 6400; sequence 340, query chunks 128, accumulation 1, f32 master weights, seed 42, 50 epochs capped at 40 optimizer steps, LR 5e-4. Dataset: `D:\Coding\_scratch\e2e\corpus.jsonl`; tokenizer: `fixtures`. Runs are sequential, one trial per cell.

`mean logged tok/s` is the arithmetic mean of the actual single-step rates printed at steps 20, 30 and 40. The last printed rate is also shown. These are measured training-step rates, not total-run tokens divided by wall time: initial NVRTC compilation/warmup and checkpoint saving are excluded. Averages are not computed for incomplete/invalid cells. Laptop clock/thermal variation and allocator state affect single trials; small differences are not evidence of a speedup.

Peak memory is the maximum device-wide `nvidia-smi memory.used` sample (approximately 0.5-second sampling, including startup/save). It includes graphics/context/workspace memory and can miss shorter peaks. After-step-1 is the trainer's actual CUDA used-memory snapshot, from a different API. Neither column is process-only tensor allocation, and neither is an estimated model-memory formula.

| dtype | batch | fused | checkpoint | mean logged tok/s (20/30/40) | step-40 tok/s | sampled peak MiB | after-step-1 MiB | result |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| bf16 | 8 | off | off | 14098.1 | 14303.4 | 7457 | 2288.5 | 40 steps, exit 0 |
| bf16 | 8 | off | on | 12199.5 | 12269.1 | 3955 | 2352.5 | 40 steps, exit 0 |
| bf16 | 8 | on | off | 24711.5 | 24701.2 | 3228 | 2352.5 | 40 steps, exit 0 |
| bf16 | 8 | on | on | 21163.8 | 21351.3 | 2936 | 2352.5 | 40 steps, exit 0 |
| bf16 | 16 | off | off | 16047.0 | 16282.1 | 10459 | 2384.5 | 40 steps, exit 0 |
| bf16 | 16 | off | on | 14212.8 | 15383.6 | 6069 | 2416.5 | 40 steps, exit 0 |
| bf16 | 16 | on | off | 27996.9 | 27461.3 | 3918 | 2352.5 | 40 steps, exit 0 |
| bf16 | 16 | on | on | 22803.2 | 22452.3 | 3307 | 2320.5 | 40 steps, exit 0 |
| bf16 | 24 | off | off | 2622.9 | 2759.8 | 11880 | 2416.5 | 40 steps, exit 0 |
| bf16 | 24 | off | on | 14238.2 | 15194.2 | 7859 | 2320.5 | 40 steps, exit 0 |
| bf16 | 24 | on | off | 29320.2 | 29457.0 | 4824 | 2352.5 | 40 steps, exit 0 |
| bf16 | 24 | on | on | 24728.7 | 25043.0 | 3769 | 2352.5 | 40 steps, exit 0 |
| bf16 | 32 | off | off | — | — | 11955 | 2416.5 | excluded after deadline; valid log through step 30 (1106.4 tok/s) |
| bf16 | 32 | off | on | 13897.3 | 14310.0 | 9232 | 2384.5 | 40 steps, exit 0 |
| bf16 | 32 | on | off | 29568.5 | 29040.1 | 7625 | 2320.5 | 40 steps, exit 0 |
| bf16 | 32 | on | on | 25366.2 | 29047.5 | 4592 | 2288.5 | 40 steps, exit 0 |
| f32 | 8 | off | off | 9851.9 | 10310.5 | 8884 | 2474.5 | 40 steps, exit 0 |
| f32 | 8 | off | on | 8840.9 | 9164.6 | 3709 | 2346.5 | 40 steps, exit 0 |
| f32 | 8 | on | off | 13967.0 | 12811.0 | 4202 | 2378.5 | 40 steps, exit 0 |
| f32 | 8 | on | on | 12030.4 | 12409.4 | 2986 | 2314.5 | 40 steps, exit 0 |
| f32 | 16 | off | off | 12236.1 | 13780.7 | 11442 | 2410.5 | 40 steps, exit 0 |
| f32 | 16 | off | on | 10289.7 | 10913.4 | 5059 | 2314.5 | 40 steps, exit 0 |
| f32 | 16 | on | off | 17860.0 | 17550.9 | 7074 | 2314.5 | 40 steps, exit 0 |
| f32 | 16 | on | on | 13725.9 | 14544.2 | 4074 | 2282.5 | 40 steps, exit 0 |
| f32 | 24 | off | off | 1576.4 | 1954.0 | 11879 | 2826.5 | 40 steps, exit 0 |
| f32 | 24 | off | on | 10096.8 | 10544.9 | 6470 | 2250.5 | 40 steps, exit 0 |
| f32 | 24 | on | off | 18201.4 | 20797.3 | 9962 | 2218.5 | 40 steps, exit 0 |
| f32 | 24 | on | on | 15325.8 | 16202.8 | 3818 | 2250.5 | 40 steps, exit 0 |
| f32 | 32 | off | off | — | — | 11977 | 2890.5 | 530 s timeout; last log step 30 (1075.8 tok/s) |
| f32 | 32 | off | on | 9082.5 | 9112.2 | 7732 | 2314.5 | 40 steps, exit 0 |
| f32 | 32 | on | off | 16308.1 | 11839.1 | 11700 | 2282.5 | 40 steps, exit 0 |
| f32 | 32 | on | on | 15634.2 | 16270.9 | 4762 | 2282.5 | 40 steps, exit 0 |

Raw per-run stderr/stdout, memory samples, and measurement records are under `target/08b-logs/matrix-cp{0,1}-{dtype}-b{batch}-{on,off}.*`. Parsed observations: `target/08b-final-results.json`. All completed runs had finite logged loss/gradient norm and zero skipped steps.

**Timeout and cleanup audit:** the unfused, non-checkpointed batch-32 runs reached the 530-second watchdog. In the first bf16 trial, process-tree `taskkill` failed with Access denied; the child continued until its final log at 11:05:13 UTC, approximately 620 seconds after launch. This exceeded the required ten-minute command limit. Its post-watchdog step-40 data is excluded; the table retains only observations through step 30 before the deadline. The harness was changed to native `Stop-Process` plus `WaitForExit`, checks executable paths and rejects a pre-existing worktree training process. The subsequent f32 trial stopped at 530.367 seconds; its partial data is explicitly labeled. An interrupted trial started after the first cleanup failure was discarded and rerun. No worktree training process was left running.

### Observed gains and limits

- At bf16 batch 8, mean logged throughput improved from **14098.1 to 24711.5 tok/s**; sampled peak fell from **7457 to 3228 MiB**.
- At bf16 batch 16, mean logged throughput improved from **16047.0 to 27996.9 tok/s (1.745x)**; sampled peak fell from **10459 to 3918 MiB**. The target of at least 1.5x is met at these equal batches.
- Fused bf16 batch 24/32 completed without the old cliff: means **29320.2 / 29568.5 tok/s**, sampled peaks **4824 / 7625 MiB**. These larger-batch gains include avoiding the unfused memory cliff.
- Checkpointing reduces memory and usually costs recomputation time at small batches. It can improve speed when avoiding the cliff: unfused bf16 batch 24 changed from **2622.9 to 14238.2 mean logged tok/s**, peak **11880 to 7859 MiB**. Fused f32 batch 32 changed from **11700 to 4762 MiB** sampled peak; mean logged rates **16308.1 / 15634.2 tok/s** (off/on checkpoint), with a particularly slow final non-checkpointed step.
- F32 gains at batches 8 and 16 are smaller: mean rates **9851.9 -> 13967.0** and **12236.1 -> 17860.0 tok/s**. These cells do not reach 1.5x. F32 batch 32 still shows capacity pressure without checkpointing.
- Matched f32 batch-16 seed-42 step-10 loss: **6.0572 off / 6.0572 on**, zero relative difference at printed precision, within the required 1%. Fused loss decreased to **5.7149** at step 40 (unfused **5.7150**). This is a short numerical/throughput validation, not a model-quality evaluation.

### Kept steps, rejected variants, and unavailable work

1. **Kept RMSNorm:** f32 accumulation and f32 weight gradients; f32/bf16/f16 input storage. Initial b8 step-40 A/B: **13782.9 off / 18842.4 on tok/s**, sampled peaks **7800 / 6878 MiB**.
2. **Kept QK-norm + RoPE:** includes layout conversion, preserves intermediate reduced-precision rounding. Initial b8 final rate **20480.6 tok/s**, peak **6261 MiB**.
3. **Kept SwiGLU:** initial b8 final rate **23914.6 tok/s**, peak **6261 MiB**; clean b16 final **25929.9 tok/s**, peak **8814 MiB**. Isolated bf16 [2720,2432] forward/backward trials: reference **3.078496 / 2.702114 ms**, fused **1.851478 / 1.631534 ms**. Residual-add fusion was optional and not implemented; no profile evidence justified it.
4. **Kept cross-entropy:** initial b8 final **23840.8 tok/s**, peak **3219 MiB**; b16 final **28261.8 tok/s**, peak **4015 MiB**. Label validation, ignore_index=-100, finite zero loss and exact zero gradients for zero-valid batches are covered.
5. **Kept optional activation checkpointing:** explicit reverse-layer recomputation and parameter-only GradStore accumulation, including tied embeddings, MoE auxiliary losses and LoRA. **Rejected whole-GradStore merging:** Candle also returns gradients for constants; retaining them across layers defeated memory savings. Fixed to accumulate only original trainable parameter leaves. Also fixed detached first-pass CPU norms selecting an inference rounding path. An early overlapping GPU timing/training trial was excluded and rerun sequentially.
6. **FlashAttention unavailable and reverted:** optional `candle-flash-attn 0.11.1` was not cached. Offline Cargo reported `no matching package named candle-flash-attn found`; an online retry (30-second HTTP timeout, zero retries) failed to connect to `index.crates.io:443` while fetching registry `config.json`. No feature/dependency remains. Windows/MSVC/CUDA build compatibility and performance could not be tested. Log: `target/08b-flash-attempt.log`.

CUDA parity tests compare forward/input/weight gradients to CPU and eager GPU references using relative max-norm error (1e-5 f32, 2e-2 bf16/f16). They cover odd sizes, head widths 64/96, offset RoPE tables, invalid/ignored labels and trainable table gradients. Normalization widths above 12288 use reference math to respect the backward kernel's 48 KiB shared-memory bound; additional 16385/12290-width tests pass. CPU checkpoint tests compare every parameter gradient within 1e-5 absolute on dense, tied, MoE and LoRA models with masks/chunks/loss scaling. The four PyTorch fixture parity tests remain unchanged.

### What remains slow (retained path)

A separate synchronized `--profile` run used bf16 batch 16, fused on, checkpoint off, chunks 128 and 20 steps. The step-20 report averages steps 11-20, excluding NVRTC warmup: **195.09 ms/step** = data **5.24**, H2D **0.03**, forward **33.98**, loss **0.48**, backward **125.37 (64.3%)**, clipping **8.58**, AdamW **21.40 ms (11.0%)**. Backward remains dominant; optimizer/clipping are now material too. The first ten-step average includes compilation and is not a steady-state result.

The separately synchronized per-op forward capture at step 2 totals **69.52 ms**: norms **6.12**, QK-norm/RoPE **5.25**, scores/mask/softmax/value attention **25.00**, MLP **21.10**, QKV projections **7.12**, output projections **2.19**, embedding **0.13**, LM head **2.60 ms**. Those extra per-block synchronizations make this total different from the phase average. Attention is still decomposed/query-chunked; no flash-style attention/backward is present. Log: `target/08b-final-profile.log`.

### Final verification

| Command | Observed result |
| --- | --- |
| `cargo fmt --all -- --check` | exit 0, no output |
| `cargo clippy --workspace --all-targets -- -D warnings` | exit 0, Finished dev profile, no warnings |
| `cargo build --workspace` | exit 0, Finished dev profile |
| `cargo test --workspace` | exit 0; 71 passed, 0 failed, 0 ignored |
| `cmd /c scripts\cuda-env.bat cargo test --workspace --features cuda` | exit 0; 78 passed, 0 failed, 1 ignored |

The ignored test is the explicitly invoked manual `swiglu_gpu_timing` performance measurement; all correctness tests ran. The raw logs were kept locally and are not part of the repository. An existing device-resolution test that assumed CUDA was absent was corrected to check actual accelerator availability; no correctness test was disabled.

The per-step progress log kept during development is not in the repository; the original brief for this work is archived in [`docs/history/08b-fused-kernels.md`](docs/history/08b-fused-kernels.md).

## Independent re-run and upstream comparison (2026-12-12)

Re-run on the merged `main` binary, 64M model, seq 340, bf16, `--attn-chunk 128`, 40 steps, logged tok/s at step 40 (single run each, laptop-GPU noise about 5-10%):

| Batch | Fused off | Fused on | Fused on + `--grad-checkpoint` | Fused off + `--grad-checkpoint` |
| --- | --- | --- | --- | --- |
| 8 | 15.0k | 24.5k | n/a | n/a |
| 16 | 17.6k | 30.3k | n/a | n/a |
| 24 | 2.4k (VRAM cliff) | 32.0k (34.1k in an earlier run) | 26.2k | 14.1k |

Losses at matching steps agree to about three decimals between fused and unfused runs, and no steps were skipped.

**Upstream comparison (estimate only).** Upstream MiniMind reports about 1.21 h per epoch of `pretrain_t2t_mini` (1.2 GB JSONL) for the 64M model on one RTX 3090. Assuming 3-4.5 bytes per token with the 6400-token vocabulary (about 0.27-0.4B tokens), that is roughly 55-90k tok/s. Rustral's 32-34k tok/s on a laptop RTX 4080 is probably about 0.5-0.8x of that after hardware adjustment. The sequence length, dataset and GPU differ, and no PyTorch GPU run was made here, so this is not a measured result.
