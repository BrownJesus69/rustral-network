# Building and running with CUDA (verified on Windows 11 + RTX 4080 Laptop, CUDA 13.4)

```powershell
winget install --id Nvidia.CUDA --version 13.4   # match your driver's CUDA version (see `nvidia-smi`)
.\scripts\build-cuda.bat                           # sets up MSVC, CUDA_PATH, nvcc flags and runs cargo build --release --features cuda
```

Gotchas found while doing this:
- CUDA 13 headers require MSVC's conforming preprocessor, otherwise `nvcc` fails with `C1189 ... traditional preprocessor`. The script passes it via `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"`.
- `nvcc` must find `cl.exe`: build from a VS 2022 developer environment (`vcvars64.bat`), which the script calls.
- At run time `cublas`/`curand` DLLs must be on `PATH` (`%CUDA_PATH%\bin` and `%CUDA_PATH%\bin\x64`).
- Pick a toolkit version supported by the `cudarc` crate (up to 13.4 for candle 0.11.1) and not newer than the driver supports.
- `rustral doctor` prints which devices are usable.

## Measured on this machine (RTX 4080 Laptop 12 GB, F32 unless noted)

| Check | Result |
|---|---|
| Full-size 63.9M checkpoint from the original code, last-position logits vs PyTorch | max abs diff 3.0e-6 on CUDA (5.0e-6 on CPU), argmax 24/24 |
| 5M model, 156 pretrain steps, CPU vs CUDA | CPU 1.3k tok/s (8 min) vs CUDA ~37k tok/s (17 s); loss at step 20 identical (6.4659), final 4.6887 vs 4.6839 |
| 64M model, seq 340, batch 4 / 8, f32 | ~7.5k / ~9.5k tok/s |
| 64M model, seq 340, batch 8, bf16 (weights stored in bf16) | ~11.6k tok/s |
| 64M model, seq 340, batch 16, f32 or bf16 | runs out of VRAM; throughput collapses to a few hundred tok/s and the trainer prints the VRAM-cliff warning |

These are short (40-step) runs on one laptop GPU, not tuned numbers; see `BENCHMARKS.md` for CPU results.
