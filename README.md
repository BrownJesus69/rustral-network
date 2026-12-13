# Rustral Network

[![crates.io](https://img.shields.io/crates/v/rustral-cli.svg)](https://crates.io/crates/rustral-cli)
[![CI](https://github.com/BrownJesus69/rustral-network/actions/workflows/ci.yml/badge.svg)](https://github.com/BrownJesus69/rustral-network/actions/workflows/ci.yml)
[![License](https://img.shields.io/crates/l/rustral-cli.svg)](LICENSE)

Rustral Network is a Rust toolkit for training and serving small language models, created and maintained by [BrownJesus69](https://github.com/BrownJesus69), inspired by [MiniMind](https://github.com/jingyaogong/minimind).

Built on `candle-core` and `candle-nn`, it brings tokenization, dataset inspection, pretraining, SFT, LoRA, DPO, distillation, GRPO/CISPO, checkpoint conversion, interactive chat, and OpenAI-compatible serving into one `rustral` CLI. Training and serving run without Python.

## Why I built Rustral

MiniMind provided a practical reference for understanding small language models. I used its architecture and PyTorch outputs as a starting point, then built a Rust implementation around the problems I wanted to work on: reliable training, explicit errors, correct streaming, and measurable performance on my own hardware.

My work here includes the six-crate workspace, a shared training loop with resumable optimizer state, safer SFT supervision, sorted MoE dispatch and top-1 router gradients, incremental streaming parsers, and differentiable fused CUDA kernels. The model design, configuration and tokenizer conventions retain MiniMind lineage; these engineering changes are documented and testable in this repository.

| Rustral work | Evidence you can inspect |
|---|---|
| Sorted MoE dispatch and nonzero top-1 router gradients | [Implementation](crates/rustral-model/src/mlp.rs), [dispatch test](crates/rustral-model/src/mlp_tests.rs), [gradient tests](crates/rustral-model/src/model.rs) |
| SFT masking before truncation, with empty-supervision rows dropped and counted | [Implementation](crates/rustral-data/src/sft.rs), [regression tests](crates/rustral-data/tests/datasets.rs) |
| Exact training resume and recovery from nonfinite gradients | [Shared trainer](crates/rustral-train/src/trainer.rs), [resume and NaN-guard tests](crates/rustral-train/tests/train_loop.rs) |
| Streaming tool calls kept out of ordinary response text | [Parser](crates/rustral-serve/src/tool_parser.rs), [tests across every two- and three-way byte split](crates/rustral-serve/tests/tool_parser_tests.rs) |
| CPU inference optimizations, fused CUDA operations and activation checkpointing | [Benchmark report](BENCHMARKS.md), [fused operations](crates/rustral-model/src/fused/), [checkpoint gradient tests](crates/rustral-model/tests/activation_checkpoint.rs) |

See [design lineage and evidence](docs/PROVENANCE.md) for what comes from MiniMind, what was implemented for Rustral, and the limits of these checks. [`ISSUES.md`](ISSUES.md) tracks the reference project's issues that informed this work, including partial and unimplemented items. These are changes in Rustral; they do not imply fixes were contributed upstream.

## Status (what is verified, what is not)

Verified on Windows 11 (i9-14900HX): CPU `cargo test --workspace` has 71 passing tests; workspace build, `clippy -D warnings` and `fmt` pass without CUDA. CUDA fused forward/backward and checkpoint gradient tests also pass on the RTX 4080 Laptop.

- **Numerical parity with the reference PyTorch code**: golden fixtures (dense, MoE top-1, MoE top-2, YaRN) match full and KV-cache logits to 1e-4, loss to 1e-5, and greedy token IDs exactly ([parity tests](crates/rustral-model/tests/parity.rs); fixtures are produced by [the generator](tools/gen_fixtures.py) using MiniMind).
- **Upstream checkpoint compatibility**: a full-size (63.9M-parameter, default config) checkpoint saved as a `.pth` by the original code converts with `rustral convert --from-pth` and the Rust forward pass matches PyTorch logits to ~5e-6 (see `tools/gen_pth_compat.py`, `crates/rustral-model/examples/logits.rs`). Not yet tried on the published pretrained MiniMind weights.
- **Chat template + tokenizer**: byte-exact against `transformers` for plain, system, multi-turn, reasoning, tool-call and generation-prompt cases.
- **Trainers**: overfit, exact resume, NaN-guard, LoRA identity/merge, DPO (ln 2 at init), distillation, GRPO/CISPO (toy task) tests.
- **Measured CPU speed** (see `BENCHMARKS.md`): prefill ~1.4x and KV-cache decode ~1.13x faster than the first working version.

Not verified / known limits:
- **CUDA is verified** on one machine (RTX 4080 Laptop 12 GB, CUDA 13.4, Windows). Differentiable fused RMSNorm, QK-norm/RoPE, SwiGLU and cross-entropy are enabled by default (`--fused-ops on|off`); optional `--grad-checkpoint` trades recomputation for memory. Independent re-run, 64M model, seq 340, bf16, 40 steps, logged tok/s at step 40 (laptop-GPU noise about 5-10%): batch 8 **15.0k -> 24.5k**, batch 16 **17.6k -> 30.3k** (fused off -> on, losses agree to ~3 decimals); batch 24 **~2.4k (VRAM cliff) -> 32-34k**; batch 24 with `--grad-checkpoint` **14.1k (fused off) / 26.2k (fused on)**. F32 gains are smaller. The complete 32-case matrix and its audit are in [`BENCHMARKS.md`](BENCHMARKS.md). Attention is still query-chunked; FlashAttention could not be fetched, so it is unverified. See [`docs/CUDA.md`](docs/CUDA.md) for commands and limits. Metal has never been run.
- **Versus the original (estimate, not measured)**: upstream reports ~1.21 h per epoch of `pretrain_t2t_mini` (1.2 GB) for the 64M model on one RTX 3090, which back-calculates to roughly 55-90k tok/s under assumed 3-4.5 bytes/token. Rustral's 32-34k tok/s on a laptop 4080 is therefore probably about 0.5-0.8x of upstream throughput after adjusting for hardware. No PyTorch GPU baseline was run on this machine, so treat this as an educated guess.
- **CI is CPU-only** (Ubuntu and Windows runners run `fmt`, `clippy -D warnings` and `cargo test --workspace` without the `cuda` feature). All CUDA results above, including the fused-kernel and checkpoint gradient tests, were produced by hand on one machine and are not re-checked by CI.
- MKL builds but could not run on the dev machine (missing Intel runtime DLL).
- GRPO ships rule-based rewards only; neural reward models are not implemented.
- No real-scale training run has been done, so there are no quality numbers (loss/perplexity vs the original) yet.

## Workspace Crates

| Crate | Purpose |
|---|---|
| `rustral-model` | `RustralModel` (RMSNorm, RoPE + YaRN, GQA with QK norm and KV cache, dense SwiGLU and sorted-dispatch MoE, LoRA, causal LM loss, generation, `.pth`/HF weight conversion) |
| `rustral-tokenizer` | Pure-Rust byte-level BPE tokenizer, training, and chat template rendering |
| `rustral-data` | Random-access JSONL indexing, pretrain/SFT/DPO/prompt datasets, safe SFT label masking, and dataset stats |
| `rustral-train` | Unified training loop (`pretrain`, `sft`, `lora`, `dpo`, `distill`, `grpo`/`cispo`), decoupled `AdamW`, NaN guards, and exact resume |
| `rustral-serve` | Axum OpenAI-compatible HTTP server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`) with FIFO worker queue and streaming `<tool_call>`/`<think>` parser |
| `rustral-cli` | Single entry point binary `rustral` |

## Install

The six crates are published on crates.io. To install the `rustral` command line tool (CPU build, requires Rust >= 1.80):

```bash
cargo install rustral-cli
rustral --version
```

The libraries are available individually as `rustral-model`, `rustral-tokenizer`, `rustral-data`, `rustral-train` and `rustral-serve`. GPU backends are optional cargo features; see below.

## Build & Diagnostics

```bash
# Build CPU binary (default; requires Rust >= 1.80)
cargo build --release -p rustral-cli

# Optional GPU backends
# cargo build --release -p rustral-cli --features cuda
# cargo build --release -p rustral-cli --features metal

# Check version, compiled features, device availability, dtype support, and CPU matmul GFLOPS
rustral --version
rustral doctor
```

## Quick-Start: End-to-End Workflow

### 1. Train (or inspect) a Tokenizer

```bash
# Train a byte-level BPE tokenizer from JSONL or plain-text files
rustral tokenizer train \
  --input data/pretrain.jsonl data/sft.jsonl \
  --vocab-size 6400 \
  --out ./tokenizer

# Inspect how text tokenizes
rustral tokenizer encode "Hello from Rustral Network" --tokenizer ./tokenizer
```

### 2. Validate Dataset Format & Supervision Stats

```bash
# Pretrain JSONL: {"text": "..."}
rustral data stats --file data/pretrain.jsonl --tokenizer ./tokenizer --mode pretrain --max-seq-len 512

# SFT JSONL: {"conversations": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
rustral data stats --file data/sft.jsonl --tokenizer ./tokenizer --mode sft --max-seq-len 512
```

`data stats` reports sample counts, token totals, truncated samples, `dropped_no_supervision` counts (SFT rows whose assistant reply falls past `--max-seq-len`), and 1-based malformed line numbers.

### 3. Pretrain

```bash
rustral train pretrain \
  --data data/pretrain.jsonl \
  --tokenizer ./tokenizer \
  --out ./run \
  --preset tiny \
  --device auto \
  --dtype f32
```

Weights are exported to `./run/out/pretrain_128.safetensors` and exact resumable state is saved in `./run/checkpoints/pretrain_128_resume/`.

### 4. Supervised Fine-Tuning (SFT)

```bash
rustral train sft \
  --data data/sft.jsonl \
  --tokenizer ./tokenizer \
  --out ./run \
  --preset tiny \
  --from-weight ./run/out/pretrain_128.safetensors \
  --device auto \
  --dtype f32
```

Pass `--resume` to continue cleanly from `./run/checkpoints/full_sft_128_resume/`.

### 5. LoRA Fine-Tuning & DPO Post-Training

```bash
# Frozen-base LoRA fine-tuning + merge into standalone weights
rustral train lora \
  --data data/sft.jsonl \
  --tokenizer ./tokenizer \
  --out ./run \
  --preset tiny \
  --from-weight ./run/out/full_sft_128.safetensors \
  --lora-rank 16

rustral lora merge \
  --base ./run/out/full_sft_128.safetensors \
  --lora ./run/out/lora_128.safetensors \
  --out ./run/out/merged_128.safetensors

# Direct Preference Optimization (DPO) on {"chosen": [...], "rejected": [...]}
rustral train dpo \
  --data data/dpo.jsonl \
  --tokenizer ./tokenizer \
  --out ./run \
  --preset tiny \
  --from-weight ./run/out/full_sft_128.safetensors \
  --beta 0.1 \
  --ref-cache bf16
```

White-box distillation (`rustral train distill`) and GRPO/CISPO (`rustral train grpo`) follow the same CLI pattern; see [`crates/rustral-train/README.md`](crates/rustral-train/README.md).

### 6. Interactive Chat (or One-Shot Prompt)

```bash
# Interactive terminal session (/reset clears history, /exit quits)
rustral chat \
  --weights ./run/out/full_sft_128.safetensors \
  --config ./config.json \
  --tokenizer ./tokenizer \
  --system "You are a concise assistant." \
  --temperature 0.7 \
  --top-p 0.9 \
  --max-new-tokens 256 \
  --history 10

# One-shot non-interactive prompt
rustral chat \
  --weights ./run/out/full_sft_128.safetensors \
  --config ./config.json \
  --tokenizer ./tokenizer \
  --prompt "Summarize what Rustral Network does."
```

### 7. Serve OpenAI-Compatible HTTP API

```bash
rustral serve \
  --weights ./run/out/full_sft_128.safetensors \
  --config ./config.json \
  --tokenizer ./tokenizer \
  --host 127.0.0.1 \
  --port 8998 \
  --max-queue 64 \
  --device auto
```

Query the running server:

```bash
curl -s http://127.0.0.1:8998/health
curl -s http://127.0.0.1:8998/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "full_sft_128",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": false,
    "max_tokens": 128
  }'
```

## Loading Original MiniMind / HuggingFace Checkpoints

Convert upstream PyTorch `.pth` checkpoints (stripping `module.` prefixes, dropping `freqs_*` buffers, and reconciling tied `lm_head.weight`) or HuggingFace directories (`model.safetensors` / sharded `model.safetensors.index.json`) into Rustral `.safetensors`:

```bash
# From original PyTorch MiniMind .pth
rustral convert --from-pth minimind.pth --config config.json --out minimind.safetensors

# From a HuggingFace model directory (optionally cast to FP16)
rustral convert --from-hf ./hf-minimind --out minimind_f16.safetensors --to-f16

# Cast an existing safetensors file to FP16
rustral convert --from-safetensors minimind.safetensors --to-f16 --out minimind_f16.safetensors
```

## Shell Completions & Global Flags

```bash
# Global log verbosity: error | warn | info | debug | trace
rustral --log-level warn doctor

# Generate shell completions
rustral completions powershell > rustral.ps1
rustral completions bash > rustral.bash
rustral completions zsh > _rustral
```

## Verification

```bash
cargo build --workspace
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

## Contributing, Security, License

- Contributions: see [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md). Release history is in [`CHANGELOG.md`](CHANGELOG.md).
- Security: `rustral serve` has no authentication and binds `127.0.0.1` by default. Read [`SECURITY.md`](SECURITY.md) before exposing it, and report vulnerabilities privately as described there.
- License: Apache-2.0 ([`LICENSE`](LICENSE)). MiniMind is the architectural reference and source of the tokenizer fixtures; see [`NOTICE`](NOTICE) and [design lineage and evidence](docs/PROVENANCE.md). Datasets used to train MiniMind may carry their own licenses.
