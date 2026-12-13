# Plan 07 - Measured performance work on rustral-model (CPU, parity-gated)

**Working directory:** the git worktree you were started in. Read `AGENTS.md` first.

## Goal
Make the forward pass, decoding and training step measurably faster WITHOUT changing numerics beyond tolerance. Every optimisation must be justified by a before/after benchmark recorded in `BENCHMARKS.md`, and must keep `cargo test -p rustral-model` (the PyTorch parity tests) green.

## Scope
`crates/rustral-model/**` only (src, benches, tests, Cargo.toml) plus a new top-level `BENCHMARKS.md`. Do not touch other crates, root Cargo.toml, `plans/`, `fixtures/`, `AGENTS.md`. Public function signatures used by other crates (`RustralModel::new/forward`, `KvCache`, `generate`, `apply_lora`, `RustralConfig`) must stay source-compatible (additive changes fine).

## Steps (in this order; commit-sized, measure each)
1. **Benchmarks first** (`benches/` using `criterion`, `harness = false`): (a) prefill forward, default config (hidden 768, 8 layers, 8 heads, 4 kv heads, vocab 6400, dense, random init), batch 4 x seq 340, F32 CPU; (b) decode 64 tokens with KV cache from a 32-token prompt (report tokens/s); (c) MoE forward (4 experts, top-1) sorted-dispatch vs a naive per-expert-loop baseline kept in the bench file; (d) forward+backward of one training step, batch 4 x seq 128. Record the baseline numbers (and the CPU model / thread count) in `BENCHMARKS.md` BEFORE any optimisation.
2. **KV cache**: preallocate and `slice_set` into a capacity-doubling buffer instead of `Tensor::cat` every step (removes O(n^2) copying). Keep the existing `KvCache` public API working.
3. **Prefill logits**: during generation prefill compute `lm_head` only for the last position (`logits_to_keep`), never the full `[B,T,V]`.
4. **Fused ops**: evaluate `candle_nn::ops::{softmax_last_dim, rms_norm, swiglu}` and `candle_nn::rotary_emb::rope` (or `rope_thd`) as replacements for the hand-written versions; adopt each ONLY if parity tests still pass and the benchmark improves. Keep the f32-accumulation semantics of RMSNorm.
5. **Attention**: cache the causal mask per (seq_len, offset) instead of rebuilding; avoid materialising `repeat_kv` copies if a broadcast/matmul formulation (reshape query heads into `[B, n_kv, n_rep*T, d]`) is faster; benchmark both.
6. **Linear layers**: ensure weights are stored so matmul uses the fast layout (pre-transposed/contiguous once at load, not per call); fuse q/k/v projections into one matmul only if it benchmarks faster AND state-dict names/loading are unchanged (fuse at load time, keep file format).
7. **Optional accelerator features** in Cargo.toml: `mkl` and `accelerate` forwarding to candle (do not require them to build). Document how to enable them in `BENCHMARKS.md`; if you can build with `mkl`, benchmark it, otherwise say so explicitly.
8. Add a `--bench`-free regression test `tests/perf_sanity.rs` asserting a decode of 32 tokens with KV cache equals the no-cache decode (already in parity) and that the preallocated cache grows correctly across capacity boundaries (prompt 1, 7, 8, 9, 33 tokens).

## Done when
1. `cargo fmt --all -- --check`, `cargo clippy -p rustral-model --all-targets -- -D warnings`, `cargo test -p rustral-model` pass; the 4 parity tests unchanged and green.
2. `cargo bench -p rustral-model` runs; `BENCHMARKS.md` has a table: benchmark | baseline | after each adopted step | speedup, plus a short "tried and rejected" list with the numbers for anything that did not help. Report real numbers, never estimates.
3. Overall: decode tokens/s and prefill time improved; if a step gave no gain, revert it and record that.

## Constraints
No `unsafe`; no `unwrap/expect` outside tests/benches; files < 400 lines; no behaviour change.
