# Build history

These are the task specifications used to build Rustral Network, kept unchanged for transparency about how the project was made. They are historical documents, not current documentation.

- Each plan was a self-contained brief handed to an implementation agent, with a scope, constraints and acceptance criteria.
- Paths such as `D:\Coding\_refs\minimind` and `D:\Coding\_scratch\...` refer to the original developer's machine (a local checkout of upstream MiniMind and a scratch corpus). They do not exist in this repository.
- Benchmark numbers quoted in the plans are the starting points; the measured results are in [`BENCHMARKS.md`](../../BENCHMARKS.md).
- A plan describes intent; see `git log` and the code for what actually landed.

| Plan | Topic |
|---|---|
| `01-model.md` | Model: config, RMSNorm, RoPE + YaRN, GQA, MoE, LoRA |
| `02-tokenizer-data.md` | Tokenizer, chat template, datasets, label masking |
| `03-train.md` | Pretrain / SFT / LoRA trainers, checkpointing |
| `04-serve.md` | OpenAI-compatible server |
| `05-posttrain.md` | DPO, distillation, GRPO/CISPO |
| `06-cli-compat.md` | CLI, checkpoint conversion, chat |
| `07-perf.md` | CPU performance |
| `08a-gpu-train-efficiency.md` | GPU training: profiler, mixed precision, chunked attention |
| `08b-fused-kernels.md` | Fused CUDA kernels, activation checkpointing |
