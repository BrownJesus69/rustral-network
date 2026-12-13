# Plan 08a - GPU training efficiency, part A: profiling, true mixed precision, memory-lean attention

**Working directory:** the git worktree you were started in. Read `AGENTS.md` and `docs/CUDA.md` first.
**Machine facts (measured):** RTX 4080 Laptop 12 GB, CUDA 13.4, Windows 11. Run ANY cuda build/run through the wrapper so env vars are right:
`cmd /c scripts\cuda-env.bat <command ...>` e.g. `cmd /c scripts\cuda-env.bat cargo build --release -p rustral-cli --features cuda` (first build ~4 min, later incremental). CUDA kernels build with MSVC; never run cargo with `--features cuda` outside this wrapper. Never leave a GPU process running; every command must finish in < 10 minutes (use `--max-steps`). Kill stray `rustral.exe` processes you start. CPU tests (`cargo test --workspace`) must keep passing without CUDA.
**Baseline (full-size 64M model: hidden 768, 8 layers, seq 340, `rustral train pretrain` on `D:\Coding\_scratch\e2e\corpus.jsonl` with `--tokenizer fixtures --device cuda:0 --max-steps 40`):** f32 batch 4 = ~7.5k tok/s, f32 batch 8 = ~9.5k, bf16 batch 8 = ~11.6k (weights currently stored in bf16 = no master weights), batch 16 runs out of VRAM (throughput collapses to ~0.4k tok/s). 5M model (hidden 256, 4 layers) reaches ~37k tok/s. PyTorch+flash-attn reaches roughly 10x more on comparable GPUs, so there is large headroom.

## Goal
Find where GPU time and memory go, then make the 64M model train faster and fit a larger batch, without changing numerics beyond tolerance.

## Scope
`crates/rustral-train/**`, `crates/rustral-model/**` (additive or behaviour-preserving), `crates/rustral-cli/**` (new flags only), `BENCHMARKS.md` (new "GPU training" section), `docs/CUDA.md` (update numbers). Do not edit root Cargo.toml, `plans/`, `fixtures/`, `AGENTS.md`. Existing public APIs must stay source-compatible.

## Steps (measure each; keep only what helps; revert and record what does not)
1. **Profiler first.** Add `--profile` (and env `RUSTRAL_PROFILE=1`) to training that prints, every log interval, wall time per phase: data load/collate, host->device, forward, loss, backward, grad clip/norm, optimizer step, with a device synchronise (`Device::synchronize`) around each phase when profiling so GPU time is attributed correctly. Add a coarse per-op breakdown for ONE step if feasible (time per decoder-layer sub-block: attention, mlp, norms) behind the same flag. Record the baseline breakdown for f32 batch 8 and bf16 batch 8 in `BENCHMARKS.md` BEFORE optimising, and say which phase dominates.
2. **True mixed precision (`--dtype bf16|f16`)**: keep trainable parameters (Vars) and AdamW state in f32; for the forward pass cast weights to the compute dtype (cast each weight once per optimiser micro-step, cache the casts for the duration of that step), run activations in bf16, compute loss and softmax/RMSNorm accumulations in f32, gradients flow back to the f32 Vars via `to_dtype` backprop. Add `--param-dtype` (default f32) so the old pure-bf16 behaviour stays available. Tests (CPU): mixed-precision loss within 2% of f32 loss on the tiny test model; one optimiser step moves f32 master weights (not rounded bf16 copies) i.e. a tiny update smaller than bf16 resolution still changes the master weight.
3. **Memory-lean attention**: current attention materialises `[B, heads, T, T]` f32 scores (+ softmax + mask copies), kept for backward. Implement query-chunked attention (process queries in blocks of e.g. 128; each block computes its scores, softmax and weighted sum) and, for training, make the chunk loop differentiable without keeping per-block temporaries beyond what backward needs; compare peak memory and speed vs the current path across T = 340, 1024. Keep numerics identical (parity tests in `crates/rustral-model/tests/parity.rs` unchanged and green). Gate by a config/CLI option (`--attn-chunk N`, 0 = off) and pick a good default from your measurements.
4. **Memory accounting:** log CUDA memory used/total at startup and after the first step (query via `nvidia-smi` is NOT allowed in library code; use cudarc/candle device APIs if exposed, otherwise skip) and make the existing VRAM-cliff warning also print the current `--batch-size`/`--max-seq-len` and suggest a smaller batch.
5. **Fuse/trim obvious waste found by the profile** (e.g. repeated `to_dtype`/`contiguous` copies, f32 upcasts that can be skipped, `Var` clones, host syncs inside the training loop such as per-step `to_scalar` calls: do them only every log interval or batch them into a single sync). Each change needs a before/after number.
6. Final GPU benchmark table (64M model, seq 340): f32 and bf16 mixed precision at batch 4/8/12/16 (record OOM/cliff honestly) and the 5M model, tok/s and peak memory if available; update `docs/CUDA.md` and the README status sentence about memory/throughput with the NEW real numbers (do not invent any).

## Done when
1. `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` pass on CPU (no cuda feature); the 4 PyTorch parity tests unchanged.
2. A CUDA run through the wrapper completes: `rustral train pretrain` 40 steps on the 64M model with your best settings, loss finite and decreasing trend similar to baseline (baseline step-10..40 losses are 6.6 -> 6.0 for batch 4; do not expect exact equality).
3. `BENCHMARKS.md` has the profile breakdown and before/after table with real numbers and a "tried and rejected" list.

## Constraints
No `unsafe`; no `unwrap/expect` outside tests; files < 400 lines; keep every command < 10 minutes; if a step does not help, revert it.
