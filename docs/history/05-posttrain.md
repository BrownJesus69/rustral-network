# Plan 05 - Post-training: DPO, white-box distillation, GRPO/CISPO (+ DPO dataset)

**Working directory:** the git worktree you were started in. Read `AGENTS.md` first. Plans 01-04 are merged: study `rustral-train` (TrainLoop, AdamW, checkpoints, NaN guard), `rustral-data`, `rustral-model` before writing code.
**Reference (read-only):** `D:\Coding\_refs\minimind\trainer\{train_dpo.py,train_distillation.py,train_grpo.py,rollout_engine.py}` and `dataset\lm_dataset.py` (DPODataset). Re-implement in Rust.

## Goal
Add DPO, distillation and GRPO/CISPO trainers that reuse the single `TrainLoop` code path (so there is exactly one place where gradients are synchronised and clipped - this is the structural fix for upstream #853, where RL trainers bypassed DDP), and that cannot OOM on the full `[B,T,V]` logits tensor (upstream #827, #758, #845).

## Scope
`crates/rustral-train/src/{dpo.rs,distill.rs,grpo.rs,logprob.rs,reward.rs}` (+ mod wiring, tests), additive `crates/rustral-data/src/dpo.rs` (DPODataset, `Batch` variants), additive CLI subcommands in `crates/rustral-cli`. Do not edit root Cargo.toml, `plans/`, `fixtures/`, `AGENTS.md`, rustral-model forward semantics (additive helper APIs are fine, e.g. returning hidden states so log-probs can be computed in chunks).

## Required behaviour
- `logprob.rs`: `token_logprobs(hidden_or_logits, lm_head, labels, chunk)` computing `log_softmax(logits).gather(labels)` in sequence chunks (default 256 positions) so peak memory is `B*chunk*V`, not `B*T*V`; differentiable; test equals the naive computation to 1e-5 and a memory-bound test asserts the largest intermediate tensor element count <= `B*chunk*V` (instrument via a counting wrapper or by shape inspection).
- **DPO**: `DpoDataset` (chosen/rejected lists of `{role,content}`, same template + label masking as SFT, over-long pairs dropped and counted like SFT), loss `-logsigmoid(beta * ((pi_c - pi_r) - (ref_c - ref_r)))` with sequence-sum logprobs over the response mask, `beta=0.1` default, frozen reference model (no grad, computed once per batch, optional `--ref-cache` dtype bf16 to save memory). Tests: loss at policy==reference equals ln 2 within 1e-6; loss decreases and chosen-margin increases after 30 steps on a tiny synthetic preference set.
- **Distillation** (white-box): student CE + `alpha`-weighted temperature-scaled KL to a frozen teacher (`T^2` factor as in reference), masked to supervised tokens, teacher/student may differ in size but share vocab. Tests: KL==0 when student==teacher; empty-supervision batch gives finite loss (0, not NaN).
- **GRPO / CISPO** (`--loss-type grpo|cispo`): rollout via `rustral_model::generate` with sampling (`num_generations` per prompt, seeded), `RewardFn` trait (`fn reward(&self, prompt:&str, completion:&str) -> f32`) with built-in rule-based rewards (length penalty, format check for `<think>..</think>`, exact-match arithmetic checker, JSON-validity) selectable by name; a neural reward model is out of scope for this plan (leave the trait extensible). Group-normalised advantages `(r-mean)/(std+1e-4)`, per-token ratio against the old policy with clipping (`epsilon=0.2`; CISPO clamps the importance weight and keeps gradient on all tokens, see reference), KL penalty to the reference policy with `beta` (k3 estimator as in reference), completion mask excludes prompt and padding. Loss goes through the shared `TrainLoop` (accumulation, clipping, NaN guard, checkpoint/resume).
- Tool-call safe execution is NOT in this plan.
- CLI: `rustral train dpo|distill|grpo ...` with documented flags mirroring the reference where sensible.

## Done when
1. `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` pass.
2. Unit/integration tests listed above plus: GRPO advantages hand-computed example (rewards `[1,0,0,1]` -> `[1,-1,-1,1]`/(std) check numerically), clipped-objective hand example, a tiny end-to-end GRPO run (vocab 64 toy task: reward 1 when the first generated token is a chosen id) whose mean reward improves from <0.3 to >0.6 within 150 steps on CPU (seeded, deterministic), CLI smoke test for each subcommand (3 steps).
3. README section in `crates/rustral-train/README.md` for each trainer and the issue mapping (#853, #827, #758, #845).

## Constraints
CPU must pass; no `unsafe`; no `unwrap/expect` outside tests; files < 400 lines.
