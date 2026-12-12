# Plan 06 - CLI wiring (serve / chat / tokenizer / data / convert) and upstream-weight compatibility

**Working directory:** the git worktree you were started in. Read `AGENTS.md` first. Plans 01-05 and 07 are merged; read `rustral-cli/src`, `rustral-serve` README, `rustral-train` README, `rustral-model` README.
**Reference (read-only):** `D:\Coding\_refs\minimind\{eval_llm.py,scripts\convert_model.py,scripts\chat_api.py,trainer\train_tokenizer.py}`.

## Goal
Make the `rustral` binary the single entry point for the whole workflow, and let users load the ORIGINAL minimind checkpoints.

## Scope
`crates/rustral-cli/**`; additive `crates/rustral-model/src/convert.rs` (state-dict name/layout conversion + `.pth` reader); additive tests. Do not edit root Cargo.toml, `plans/`, `fixtures/`, `AGENTS.md`.

## Required behaviour
- `rustral serve --weights W --config C.json --tokenizer DIR [--host --port --max-queue --device]` -> `rustral_serve::serve`.
- `rustral chat --weights W ... [--system --temperature --top-p --top-k --max-new-tokens --open-thinking --history]`: interactive terminal chat with streamed output, `/reset`, `/exit`, history keeping, uses the chat template; `--prompt "text"` for one-shot non-interactive mode (used by tests).
- `rustral tokenizer train --input a.jsonl... --vocab-size 6400 --out DIR` and `rustral tokenizer encode "text"`.
- `rustral data stats --file X.jsonl --tokenizer DIR --mode pretrain|sft --max-seq-len N`: prints sample count, token total, truncated / dropped-no-supervision counts (surfacing upstream #887 and the #732 data-format question), malformed-line numbers.
- `rustral convert --from-pth minimind.pth --config C.json --out W.safetensors` (candle can read PyTorch pickles via `candle_core::pickle`; strip `module.` prefixes, drop `freqs_*` buffers, keep tied `lm_head.weight` handling) and `rustral convert --from-hf DIR` for a HF `model.safetensors`; `rustral convert --to-f16`. Round-trip test: converting a fixture's `weights.safetensors` and loading it gives identical logits.
- Global `--log-level`, a `rustral --version` that prints crate version and enabled features (cuda/metal/mkl), `rustral doctor` printing device availability, dtype support and a 1-second matmul GFLOPS micro-benchmark.
- Shell-completion generation (`rustral completions powershell|bash|zsh`).
- All subcommands return non-zero exit codes with a one-line error on failure (no panics, no backtraces by default).

## Done when
1. `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` pass.
2. CLI integration tests (assert_cmd or std::process): pretrain a tiny model for 5 steps -> `rustral chat --prompt` produces output and exit 0; `rustral serve` started on an ephemeral port answers `GET /health` and a non-stream chat completion, then is shut down cleanly (graceful shutdown on Ctrl-C/SIGTERM handled; test kills the child); `data stats` on a synthetic jsonl with one over-long sample reports `dropped_no_supervision=1`; `tokenizer train` works; `convert` round trip test above; bad flag -> exit code 2 and message.
3. Top-level `README.md` quick-start documents the full flow: tokenizer -> pretrain -> sft -> lora/dpo -> chat -> serve.

## Constraints
No `unsafe`; no `unwrap/expect` outside tests; files < 400 lines; CPU only for tests.
