# Plan 03 - rustral-train: pretrain / SFT / LoRA trainers + `rustral train` CLI

**Working directory:** the git worktree you were started in. Read `AGENTS.md` first. Prerequisite: plans 01 (rustral-model) and 02 (rustral-tokenizer, rustral-data) are already merged; read their READMEs and public APIs before starting.
**Reference (read-only):** `D:\Coding\_refs\minimind\trainer\{trainer_utils.py,train_pretrain.py,train_full_sft.py,train_lora.py}` and `model\model_lora.py`. Re-implement in Rust.

## Goal
Train from scratch (pretrain), fine-tune (full SFT) and LoRA-tune a Rustral model on jsonl data from the command line, with resumable checkpoints, and with the upstream training problems below designed out.

## Scope
`crates/rustral-train/**`, `crates/rustral-cli/**`, and ADDITIVE changes to `crates/rustral-model/src/` limited to LoRA support (new file `lora.rs`, plus making attention/mlp linears LoRA-capable). Do not edit root Cargo.toml (declare deps in crate Cargo.toml: `clap` with derive, `tracing`, `tracing-subscriber`, `indicatif` optional, `ctrlc`), `plans/`, `fixtures/`, `AGENTS.md`, other crates.

## Required behaviour
- `optim.rs`: own `AdamW` (decoupled weight decay, betas 0.9/0.999, eps 1e-8) over `candle_core::Var`s with exported/importable state (m, v, step) so training can resume exactly (candle_nn::AdamW hides its state). `get_lr(step,total,lr,warmup_ratio)` identical to reference (`lr*(0.1+0.45*(1+cos(pi*(step-warmup)/(total-warmup))))`, linear warmup).
- Gradient accumulation, global-norm clipping (default 1.0), loss scaling by accumulation steps. **NaN/inf guard:** if the loss or global grad norm is non-finite, skip the optimizer step, increment a `skipped_steps` counter, log a warning with step number; abort with a clear error after N consecutive skips (default 20).
- Device/dtype (`device.rs`): `--device auto|cpu|cuda:N|metal`, `--dtype f32|bf16|f16`. Always log one line `device=... dtype=...` at startup; if auto picks CPU while a GPU feature is compiled but unavailable, warn (upstream #856 silently ran on CPU). Unsupported combos return a clear error.
- Trainers share one `TrainLoop` (single gradient/optimizer code path): `pretrain` (uses `PretrainDataset`), `sft` (uses `SftDataset`), `lora` (frozen base + LoRA A/B; only A/B in the optimizer).
- **LoRA** (`rustral-model/src/lora.rs`): applied to every Linear with `in_features == out_features` (q_proj and o_proj at default dims), rank 16, `scaling = alpha/rank` (alpha defaults to rank), A ~ N(0, 0.02), B = 0; `save_lora`/`load_lora` (safetensors, names `<module>.lora.A.weight`/`.B.weight`), `merge_lora(base, lora) -> weights` producing plain weights (merged `W + scaling * B@A`).
- **Checkpoints (fixes upstream #992 duplicate exports):** `out/<name>.safetensors` = inference weights only (dtype from `--save-dtype`, default f16->use f32 if f16 unsupported, document); `checkpoints/<name>_resume/` = `state.json` (step, epoch, sampler position, seed, skipped counters, config) + `optimizer.safetensors` + `weights.safetensors` (full precision). The resume dir contains no duplicate of the `out/` weights file. `--resume` restores everything including the sampler position so the run continues exactly.
- **Run summary & presets (fixes upstream #966):** at start print a table: model params (and active params for MoE), tokens per optimizer step, total steps, epochs, max_seq_len, dtype, device; `--preset tiny|mini|small` define documented defaults. After 20 steps print measured tokens/s and the ETA for the whole run; print a WARNING if tokens/s falls below 25% of the best seen (the "VRAM cliff" symptom) .
- CLI (`rustral`): `rustral train pretrain|sft|lora --data X.jsonl --tokenizer DIR --out DIR [--hidden-size --layers --moe --max-seq-len --batch-size --accum-steps --epochs --lr --warmup-ratio --seed --device --dtype --save-interval --resume --preset]` and `rustral lora merge --base W.safetensors --lora L.safetensors --out M.safetensors`. Ctrl-C triggers a clean checkpoint + exit (no hang).
- Structured logging with `tracing`; progress line every `--log-interval` steps with loss, lr, grad-norm, tokens/s.

## Done when (run from repo root)
1. `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` pass.
2. Tests in rustral-train: (a) **overfit**: a tiny model (hidden 32, 2 layers, vocab from `fixtures/tokenizer.json`'s first 400 ids is NOT needed - use a tiny synthetic vocab=64 with a test-only tokenizer-free path) trained 150 steps on 8 fixed token sequences reaches loss < 40% of its initial loss; (b) **resume exactness**: run A trains 20 steps straight; run B trains 10 steps, checkpoints, a fresh process-state resumes and trains 10 more; final weights agree within 1e-5; (c) **NaN guard**: inject a NaN into one batch's loss; the step is skipped, counter == 1, weights unchanged by that step, training continues; (d) AdamW matches a hand-computed 3-step reference on a 2-element parameter within 1e-7; (e) LoRA: zero-initialised B means output equals base output exactly at init; after one optimizer step only A/B change and base weights are bit-identical; merge then forward equals LoRA forward within 1e-5; (f) `get_lr` matches reference values at steps 0, warmup end, mid, final.
3. CLI smoke test (test or script in `tests/`): `rustral train pretrain` on a 200-line synthetic jsonl with a tiny config for 5 steps writes `out/*.safetensors` and `checkpoints/*_resume/`, and `rustral train sft --resume` works.
4. `crates/rustral-train/README.md` explaining the design and the upstream-issue mapping rows it addresses (see `ISSUES.md`: #505/#567, #856, #966, #992, #678).

## Constraints
CPU must pass everything; GPU/metal only behind cargo features (`cuda`, `metal`) that forward to candle and are never built here. No `unsafe`, no `unwrap/expect` outside tests, files < 400 lines.
