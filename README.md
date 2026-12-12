# Rustral Network

A pure-Rust port of [MiniMind](https://github.com/jingyaogong/minimind) (Apache-2.0) built on `candle-core` and `candle-nn`, packaged as a single `rustral` CLI binary covering tokenization, dataset inspection, pretraining, SFT, LoRA, DPO, distillation, GRPO/CISPO, checkpoint conversion, interactive chat, and OpenAI-compatible serving.

See [`ISSUES.md`](ISSUES.md) for the list of upstream issues addressed by design (sorted-dispatch MoE, straight-through top-1 router gradients, full-sequence SFT label masking before truncation, incremental `<tool_call>` SSE parsing, explicit device/dtype logging, chunked post-training logprobs, and non-duplicating checkpoints).

## Workspace Crates

| Crate | Purpose |
|---|---|
| `rustral-model` | `RustralModel` (RMSNorm, RoPE + YaRN, GQA with QK norm and KV cache, dense SwiGLU and sorted-dispatch MoE, LoRA, causal LM loss, generation, `.pth`/HF weight conversion) |
| `rustral-tokenizer` | Pure-Rust byte-level BPE tokenizer, training, and chat template rendering |
| `rustral-data` | Random-access JSONL indexing, pretrain/SFT/DPO/prompt datasets, safe SFT label masking, and dataset stats |
| `rustral-train` | Unified training loop (`pretrain`, `sft`, `lora`, `dpo`, `distill`, `grpo`/`cispo`), decoupled `AdamW`, NaN guards, and exact resume |
| `rustral-serve` | Axum OpenAI-compatible HTTP server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`) with FIFO worker queue and streaming `<tool_call>`/`<think>` parser |
| `rustral-cli` | Single entry point binary `rustral` |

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
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```
