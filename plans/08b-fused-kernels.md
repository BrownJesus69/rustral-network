# Plan 08b - GPU training efficiency, part B: fused kernels with backward, activation checkpointing

**Working directory:** the git worktree you were started in. Read `AGENTS.md`, `docs/CUDA.md`, and the "GPU Training Benchmarks" section of `BENCHMARKS.md` first (they contain the profile that motivates this plan).
**How to run CUDA code:** always through the wrapper, e.g. `cmd /c scripts\cuda-env.bat cargo build --release -p rustral-cli --features cuda`, `cmd /c scripts\cuda-env.bat cargo test -p rustral-model --features cuda`. Never run cargo with `--features cuda` outside it. First build is ~4 min. Every command must finish in < 10 minutes (use `--max-steps`), never leave GPU processes running, kill stray `rustral.exe` you start. The plain CPU commands (`cargo test --workspace`, clippy, fmt) must keep passing WITHOUT the cuda feature, because CI runs on CPU-only runners.
**Machine:** RTX 4080 Laptop 12 GB, CUDA 13.4, Windows 11, MSVC. Benchmark command (64M model, seq 340): `target\release\rustral.exe train pretrain --data D:\Coding\_scratch\e2e\corpus.jsonl --tokenizer fixtures --out <tmp dir> --name big --hidden-size 768 --layers 8 --max-seq-len 340 --batch-size <B> --accum-steps 1 --epochs 50 --max-steps 40 --lr 5e-4 --log-interval 10 --device cuda:0 --dtype bf16 --attn-chunk 128`.
**Current numbers (bf16 mixed precision, attn-chunk 128):** batch 8 ~15k tok/s, batch 16 ~16-17k tok/s, batch 24 hits the VRAM cliff (~5k). Profile: backward ~70% of the step; in bf16 the decomposed elementwise ops (RMSNorm ~19% of forward, QK-norm+RoPE ~25%, softmax/attention ~35%) dominate, not the matmuls. candle's own fused `rms_norm` / `rope` ops have no backward, so training uses decomposed versions with many f32<->bf16 casts and a huge autograd tape.

## Goal
Raise training throughput and allow larger batches on the 12 GB GPU by (1) replacing hot decomposed ops with fused CUDA kernels that have a backward, and (2) adding activation checkpointing, without changing numerics beyond tolerance. Target: >= 1.5x tokens/s over the numbers above at equal batch, and batch 24+ without the VRAM cliff. Report whatever you actually measure.

## Scope
`crates/rustral-model/**`, `crates/rustral-train/**`, `crates/rustral-cli/**` (flags only), `BENCHMARKS.md`, `docs/CUDA.md`, README status paragraph. Do not edit root Cargo.toml unless a new dependency is truly required (then justify it in a comment), `plans/`, `fixtures/`, `AGENTS.md`. Public APIs stay source-compatible; CPU behaviour and the 4 PyTorch parity tests stay unchanged and green.

## Approach constraints
- Implement fused ops as candle `CustomOp` types (`CustomOp1/2/3`) with `cpu_fwd` (the existing decomposed math, so CPU is unchanged and testable), `cuda_fwd` (fused kernel) and a `bwd` that returns gradients (the backward may itself call fused kernels). Prefer compiling kernels at runtime with NVRTC through `cudarc` (no extra nvcc build step, ship the .cu source as a string in the crate); if candle-core's `cuda` feature does not expose what you need, say so and choose the simplest alternative that works. Select the fused path automatically on CUDA tensors when a runtime flag allows it (`--fused-ops on|off`, default on for CUDA) so you can A/B.
- Kernel correctness is gated by tests that exist only under `#[cfg(feature = "cuda")]` and compare fused fwd+bwd against the decomposed CPU/GPU reference on random inputs: f32 tolerance 1e-5 relative, bf16 tolerance 2e-2 relative. Cover odd sizes (rows not multiple of block size, head_dim 96 and 64).
- Work in the order below. After EACH step: keep the tree compiling, run the CPU tests, measure on GPU, and append the result (kept/rejected + numbers) to `plans/out/08b-progress.md` so partial progress is salvageable if you are cut off. Revert any step that does not measurably help.

## Steps
1. **Fused RMSNorm** (forward + backward, input dtype f32/bf16/f16, f32 accumulation, weight grad via atomic or two-stage reduction) used by decoder norms and QK-norm.
2. **Fused QK-norm + RoPE** (forward + backward) operating on `[B,T,H,D]` without materialising intermediates.
3. **Fused SwiGLU** (`silu(gate) * up`, forward + backward elementwise) and, if the profile shows it matters, fused bias-free residual adds.
4. **Fused cross-entropy** over `[N, V]` logits with `ignore_index=-100` (log-sum-exp in f32, backward writes `softmax - onehot` in place, zero-valid-token batch must return a finite 0 loss and zero grads, as in the existing `causal_lm_loss` contract).
5. **Activation checkpointing** (`--grad-checkpoint`): per decoder layer. candle has no built-in; implement by running each layer forward on detached inputs while keeping only layer inputs, then in backward re-running layer `i` with grad tracking and back-propagating the upstream gradient through it (seed trick via `(out * upstream_grad).sum()`), accumulating parameter gradients into one `GradStore`. Must give gradients equal to the non-checkpointed path within 1e-5 on CPU (add a CPU test on a tiny model, plain `cargo test`). Measure peak VRAM and tok/s at batch 16/24/32.
6. **Time-boxed (<= 25 min): `candle-flash-attn`.** Try enabling it as an optional cargo feature (`flash-attn`); if it does not build on this Windows/MSVC/CUDA 13.4 machine or is slower than the existing chunked attention, revert and document the exact error and numbers. Do not leave a broken feature in the tree.
7. Final benchmark table (64M model; f32 and bf16; batch 8/16/24/32; fused on/off; grad-checkpoint on/off) with tok/s and peak/after-step memory when available; update `BENCHMARKS.md`, `docs/CUDA.md`, and the README "Status" paragraph with the real new numbers and honest limits.

## Done when
1. `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` pass on CPU with no cuda feature (and the CPU grad-checkpoint equivalence test is included).
2. `cmd /c scripts\cuda-env.bat cargo test --workspace --features cuda` passes, including all fused-kernel parity tests.
3. A 40-step CUDA training run at batch 16 with all fused ops on has finite, decreasing loss comparable to the unfused run (step-10 loss within 1% of the unfused run for the same seed in f32).
4. Docs contain real before/after numbers, a "tried and rejected" list, and what remains slow.

## Constraints
No `unsafe` except inside the minimal FFI/kernel-launch wrapper if cudarc requires it (each `unsafe` block gets a safety comment); no `unwrap/expect` outside tests; Rust files < 400 lines; commands < 10 minutes.
