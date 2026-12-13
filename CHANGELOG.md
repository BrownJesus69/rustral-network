# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

### Added
- `rustral-tokenizer`: pure-Rust byte-level BPE tokenizer with training, loading and chat template rendering.
- `rustral-data`: random-access JSONL indexing, pretrain/SFT/DPO/prompt datasets, safe SFT label masking and dataset stats.
- `rustral-model`: RMSNorm, RoPE with YaRN, GQA attention with QK norm and KV cache, dense SwiGLU and sorted-dispatch MoE, LoRA, causal LM loss and generation.
- `rustral-train`: pretrain, sft, lora, dpo, distill and grpo/cispo trainers with decoupled AdamW, NaN guards and exact resume.
- `rustral-serve`: OpenAI-compatible HTTP server (`/health`, `/v1/models`, `/v1/chat/completions`) with streaming `<tool_call>` and `<think>` parsing.
- `rustral-cli`: single `rustral` binary, including `rustral doctor` diagnostics.
- Upstream checkpoint conversion from `.pth` and Hugging Face weights.
- Optional CUDA fused kernels (RMSNorm, QK-norm/RoPE, SwiGLU, cross-entropy) and activation checkpointing (`--grad-checkpoint`).
- Golden-fixture numerical parity tests against the original PyTorch MiniMind code.
