# Building and running with CUDA (verified on Windows 11 + RTX 4080 Laptop, CUDA 13.4)

```powershell
winget install --id Nvidia.CUDA --version 13.4   # match your driver's CUDA version (see `nvidia-smi`)
.\scripts\build-cuda.bat                           # sets up MSVC, CUDA_PATH, nvcc flags and runs cargo build --release --features cuda
```

Run every CUDA-feature Cargo command through the environment wrapper, including tests:

```powershell
cmd /c scripts\cuda-env.bat cargo build --release -p rustral-cli --features cuda
cmd /c scripts\cuda-env.bat cargo test --workspace --features cuda
```

Training supports `--fused-ops on|off` (default `on` on CUDA) and optional
`--grad-checkpoint`. Fusion covers RMSNorm, QK-norm plus RoPE, SwiGLU, and shifted
cross-entropy, including backward kernels. NVRTC compiles the embedded CUDA source
once per process; no separate nvcc step is added for these kernels. CPU execution
keeps the reference operations and does not load NVRTC. Checkpointing trades
recomputation time for memory and is off by default.

The equivalent library controls are `rustral_model::fused::set_enabled` and
`rustral_model::activation_checkpoint::set_enabled`; both affect the calling thread.
Explicit checkpoint forwards return a tape that must be consumed before updating
parameters. The CLI checkpoint flag applies to pretrain, SFT, and LoRA objectives.

Gotchas found while doing this:
- CUDA 13 headers require MSVC's conforming preprocessor, otherwise `nvcc` fails with `C1189 ... traditional preprocessor`. The script passes it via `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"`.
- `nvcc` must find `cl.exe`: build from a VS 2022 developer environment (`vcvars64.bat`), which the script calls.
- At run time `cublas`/`curand` DLLs must be on `PATH` (`%CUDA_PATH%\bin` and `%CUDA_PATH%\bin\x64`).
- Pick a toolkit version supported by the `cudarc` crate (up to 13.4 for candle 0.11.1) and not newer than the driver supports.
- `rustral doctor` prints which devices are usable.

## Historical measurements before fused training kernels

| Check | Result |
|---|---|
| Full-size 63.9M checkpoint from the original code, last-position logits vs PyTorch | max abs diff 3.0e-6 on CUDA (5.0e-6 on CPU), argmax 24/24 |
| 5M model, 156 pretrain steps, CPU vs CUDA | CPU 1.3k tok/s (8 min) vs CUDA ~37k tok/s (17 s); loss at step 20 identical (6.4659), final 4.6887 vs 4.6839 |
| 64M model, seq 340, f32 batch 8 | ~10.0k tok/s (11.4k with `--attn-chunk 128`) |
| 64M model, seq 340, bf16 mixed precision (f32 master weights), batch 8 / 16 | ~15k / ~16-17k tok/s with `--attn-chunk 128` (batch 16 used to run out of VRAM) |
| 64M model, seq 340, batch 24 | VRAM cliff, ~4-7k tok/s (the trainer prints the cliff warning) |

These are short (40-step) runs on one laptop GPU, not tuned numbers; see `BENCHMARKS.md` for CPU results.

## Fused training kernels (08b, measured 2026-12-12)

64M model, sequence 340, chunks 128, accumulation 1, f32 masters, seed 42, 40 steps:

| dtype / batch / checkpoint | fused off mean tok/s | fused on mean tok/s | sampled device peak off/on MiB | after-step-1 off/on MiB |
| --- | ---: | ---: | ---: | ---: |
| bf16 / 8 / off | 14098.1 | 24711.5 | 7457 / 3228 | 2288.5 / 2352.5 |
| bf16 / 16 / off | 16047.0 | 27996.9 | 10459 / 3918 | 2384.5 / 2352.5 |
| bf16 / 24 / off | 2622.9 | 29320.2 | 11880 / 4824 | 2416.5 / 2352.5 |
| f32 / 16 / off | 12236.1 | 17860.0 | 11442 / 7074 | 2410.5 / 2314.5 |

Mean tok/s is the arithmetic mean of the actual single-step rates logged at steps
20/30/40, excluding initial compilation/warmup. Peak is the maximum device-wide
`nvidia-smi` sample at approximately 0.5-second intervals; snapshots and peaks use
different driver APIs and include graphics/context/workspace usage. These are
observations from one run per configuration, with laptop clock/allocator variation.

Fused bf16 batch 32 completed with **29568.5 mean logged tok/s**, a **7625 MiB**
sampled peak and **2320.5 MiB** after step 1. With checkpointing it measured
**25366.2 tok/s / 4592 MiB peak / 2288.5 MiB after step 1**. Fused f32 batch 32
still showed capacity pressure; checkpointing reduced its sampled peak from
**11700 to 4762 MiB**. The full 32-case f32/bf16, batch 8/16/24/32, fused on/off,
checkpoint on/off table and raw step-40 rates are in [BENCHMARKS.md](../BENCHMARKS.md#differentiable-fused-kernels-and-checkpointing-08b-measured-2026-12-12).

Matched f32 batch-16 step-10 loss was **6.0572** with fusion off and on; fused
step-40 loss was **5.7149**. CUDA forward/backward parity covers f32/bf16/f16,
odd sizes, head widths 64/96, ignored labels and zero-valid batches. CPU checkpoint
parameter gradients match within 1e-5, including tied embeddings, MoE and LoRA.
Normalization widths above 12288 fall back to reference math to respect the
backward reduction's shared-memory bound.

Final checks: CPU format/clippy/build pass; CPU workspace tests **71 passed**.
`cmd /c scripts\cuda-env.bat cargo test --workspace --features cuda` passes with
**78 passed, 0 failed, 1 ignored** (the manual performance-timing test).

**Tried and rejected/unavailable:** accumulating complete checkpoint GradStores
retained gradients for constants and defeated memory savings; the retained path
merges only trainable parameter gradients. FlashAttention could not be acquired:
the dependency was absent from cache and registry access failed at
`index.crates.io:443`. The temporary feature/dependency was reverted; Windows
build compatibility and FlashAttention performance remain unverified.

**Limits:** unfused non-checkpointed batch-32 cells exceeded the 530-second
watchdog. The first bf16 process survived failed process-tree cleanup and ran
about 620 seconds, breaching the ten-minute limit; its post-deadline data is
excluded. Native process cleanup was then installed and verified. F32 small-batch
gains fall short of 1.5x. The retained path's warm profile still spends **64.3%**
of step time in backward, and attention remains decomposed/query-chunked. See
`BENCHMARKS.md` for the exact audit and profile.
