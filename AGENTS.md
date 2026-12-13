# AGENTS.md - Rustral Network

Rust port of jingyaogong/minimind (Apache-2.0), built to fix the upstream's open issues.
Reference Python source lives OUTSIDE this repo, in a local checkout of upstream MiniMind (read-only; never copy files from it, re-implement in Rust).

## Layout
Cargo workspace, edition 2021, Rust >= 1.80. Crates under `crates/`:
- rustral-model: config, RMSNorm, RoPE+YaRN, GQA attention w/ KV cache, SwiGLU, MoE, LoRA, CausalLM
- rustral-data: jsonl streaming, chat template, SFT label masking, packing
- rustral-tokenizer: thin layer over HF `tokenizers` (byte-level BPE, train + load)
- rustral-train: pretrain / sft / lora / dpo / distill / grpo trainers, checkpointing
- rustral-serve: axum OpenAI-compatible server
- rustral-cli: binary `rustral`
Tensor backend: `candle-core` / `candle-nn` (CPU default; `cuda` cargo feature optional, no nvcc on dev box so CUDA is never required to build/test).

## Commands (run from repo root)
- Build: `cargo build --workspace`
- Test: `cargo test --workspace`
- Lint: `cargo clippy --workspace --all-targets -- -D warnings`
- Format: `cargo fmt --all`
All four must pass before work is "done".

## Rules
- No `unsafe` unless justified in a comment. No `unwrap()`/`expect()` in library code paths that handle user data; use `thiserror` errors. Tests may unwrap.
- Never silently swallow errors (upstream bug class: bare `except:` hiding failures). Warn loudly or return Err.
- Public items get doc comments. Keep modules small.
- Numerical parity: golden fixtures in `fixtures/` come from the original PyTorch code; Rust must match within the tolerance stated in the plan.
- Do not touch files outside your plan's Scope. Do not edit `docs/history/` (archived build plans) or `AGENTS.md`; scratch plans go in the git-ignored `plans/out/`.
- Windows dev box (PowerShell/Git Bash). Paths must work cross-platform (use `std::path`).
- Commits: no AI attribution lines.
