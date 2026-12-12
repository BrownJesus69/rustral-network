# Plan 01 - rustral-model (forward pass, MoE, KV cache, loss) with PyTorch parity

**Working directory:** the git worktree you were started in (repo root contains `Cargo.toml`, `AGENTS.md`, `fixtures/`). Read `AGENTS.md` first.
**Reference (read-only, outside the repo):** `D:\Coding\_refs\minimind\model\model_minimind.py` (292 lines, the whole model). Re-implement in Rust with candle; do not copy Python.

## Goal
Implement the MiniMind causal LM in `crates/rustral-model` so that logits, loss, aux_loss, incremental (KV-cache) logits and greedy generation match the golden fixtures from the original PyTorch code.

## Scope
Only these paths: `crates/rustral-model/**` (its `Cargo.toml`, `src/**`, `tests/**`). Do NOT edit the root `Cargo.toml`, `Cargo.lock` conflicts are fine, other crates, `plans/`, `fixtures/`, `AGENTS.md`. Declare dependency versions directly in the crate Cargo.toml (use `candle-core = "0.11"`, `candle-nn = "0.11"`, `serde`, `serde_json`, `thiserror`, `rand = "0.9"`, dev-dep `approx`, `safetensors`).

## Required modules / API
- `config.rs`: `RustralConfig` (serde Deserialize, field names identical to `fixtures/*/config.json`; defaults identical to the reference MiniMindConfig, incl. `intermediate_size = ceil(hidden*pi/64)*64`). `rope_scaling: Option<RopeScaling{beta_fast,beta_slow,factor,original_max_position_embeddings,attention_factor}>`.
- `rope.rs`: `precompute_freqs_cis(head_dim, end, theta, Option<&RopeScaling>) -> (cos, sin)` identical math to the reference incl. YaRN ramp (`low=max(floor(inv_dim(beta_fast)),0)`, `high=min(ceil(inv_dim(beta_slow)), dim//2-1)`), `cos/sin` are `[end, head_dim]` (concatenated halves, multiplied by attention_factor). `apply_rotary_pos_emb` uses rotate_half.
- `norm.rs`: RMSNorm computed in f32, cast back (matches reference), weight key `weight`.
- `attention.rs`: GQA with q_norm/k_norm (RMSNorm over head_dim, applied BEFORE rope), KV cache as `Option<(Tensor,Tensor)>` per layer with seq dim concat, causal mask (offset-aware when cache present), optional `attention_mask: [B, T_total]` of 1/0 padding mask (additive -1e9 like reference), softmax in f32. repeat_kv via expand+reshape.
- `mlp.rs`: SwiGLU `FeedForward` (`gate_proj`, `up_proj`, `down_proj`, no bias) and `MoeFeedForward` (`gate` Linear, `experts.N.*`).
- **MoE dispatch (fixes upstream issue #835):** do NOT loop over experts calling `.any()`/`nonzero()` per expert. Algorithm: softmax(gate) -> top-k (indices + weights) -> flatten (token,slot) pairs -> one `arg_sort` by expert id -> ONE host read of per-expert counts (a single `to_vec1`, at most one device sync per layer) -> for each expert with count>0 `narrow` its contiguous segment, run the expert on `index_select`ed tokens, multiply by weights, `index_add` back into the output. Document the sync count in a doc comment. With `num_experts_per_tok==1` and `norm_topk_prob`, use straight-through weight `top1 - top1.detach() + 1.0` (forward value exactly 1.0, gradient flows into the router; fixes upstream #858); with k>1 normalise `w / (sum(w)+1e-20)`.
- aux loss: `load = one_hot(topk_idx).mean over tokens` (shape `[E]` after mean over tokens and slots exactly as reference: `F.one_hot(topk_idx,E).float().mean(0)` is `[k,E]`), `aux = (load * scores.mean(0)).sum() * E * coef`, computed only when `train=true` and coef>0, else scalar 0. Summed over layers.
- `model.rs`: `RustralModel::new(&RustralConfig, VarBuilder)`, weight names identical to the fixtures' `weights.safetensors` keys (e.g. `model.embed_tokens.weight`, `model.layers.0.self_attn.q_proj.weight`, `model.layers.0.mlp.experts.1.down_proj.weight`, `lm_head.weight`, `model.norm.weight`). Tied embeddings: when `tie_word_embeddings` the lm_head reuses the embedding matrix (if `lm_head.weight` is absent from the file, fall back to the embedding tensor).
  `forward(&self, input_ids:&Tensor, attention_mask:Option<&Tensor>, cache:Option<&mut KvCache>, train:bool) -> Result<ModelOutput{logits, aux_loss, hidden}>`; `logits_to_keep` support (last N positions) to save memory.
- `loss.rs`: `causal_lm_loss(logits, labels)`: shift by one, cross-entropy with `ignore_index=-100`, mean over VALID tokens; if there are zero valid tokens return a scalar `0.0` that still carries a graph (no NaN; fixes upstream #887 follow-on NaN). Implement via log_softmax + gather + mask (candle's built-in cross_entropy has no ignore index).
- `generate.rs`: `generate(model, input_ids, GenerationConfig{max_new_tokens, temperature, top_k, top_p, repetition_penalty, do_sample, eos_token_id:Option<u32>, seed}) -> Vec<Vec<u32>>`, uses the KV cache, greedy when `do_sample=false`, seeded `StdRng` otherwise. Per-sequence early stop on eos (pad finished rows with eos).
- Errors: `thiserror` enum `ModelError`; no `unwrap/expect` in non-test code.

## Done when (all must be true; run from repo root)
1. `cargo fmt --all -- --check`, `cargo clippy -p rustral-model --all-targets -- -D warnings`, `cargo test -p rustral-model` all pass.
2. Integration test `crates/rustral-model/tests/parity.rs` loads each of `fixtures/{dense,moe_k1,moe_k2,dense_yarn}/` (`config.json`, `weights.safetensors` via `VarBuilder::from_buffered_safetensors` (safe, no mmap), `io.safetensors`) and asserts, in F32 on CPU:
   - `logits` max abs diff < 1e-4 vs `io.logits` (train=true so aux is computed)
   - `loss` abs diff < 1e-5 and `aux_loss` abs diff < 1e-6 (dense aux == 0)
   - `incremental_logits`: running tokens `[:, :8]` then `[:, 8:]` through a KV cache concatenated equals `io.incremental_logits` within 1e-4
   - `greedy_ids`: `generate` with `do_sample=false`, `max_new_tokens=10`, no eos, prompt `input_ids[:, :5]` returns exactly `io.greedy_ids`
   - `rope_cos`/`rope_sin`: first 32 rows match within 1e-6 for all four cases (the YaRN case must differ from dense).
3. Unit tests: (a) with `num_experts_per_tok=1`, after `loss.backward()` on a randomly initialised model built from a `VarMap`, the gradient of `...mlp.gate.weight` is non-zero (max abs > 0) for every layer; (b) `causal_lm_loss` with all labels `-100` returns 0.0 and finite, and its backward does not produce NaN; (c) `RustralConfig` default `intermediate_size` is 768 for hidden_size 768 (ceil(768*pi/64)*64 = 2432?? compute it yourself with the formula and assert the formula's value, do not hard-code a guess); (d) MoE output equals a naive per-expert reference implementation written in the test, on random input, to 1e-5.
4. A short `crates/rustral-model/README.md` documenting the public API and the MoE sync count.

## Constraints
No `unsafe`. No GPU-specific code required (CPU build must pass; add a `cuda` cargo feature that forwards to `candle-core/cuda` and `candle-nn/cuda` but do not build it). Keep each file < 400 lines.

## Context
Reference model hyper-params: 8 query heads, 4 kv heads, head_dim = hidden/heads, rms_norm_eps 1e-6, rope_theta 1e6, vocab 6400 by default; fixtures use tiny dims (hidden 64, 2 layers, 4 heads, 2 kv heads, vocab 128). Fixtures were produced with dropout=0, so ignore dropout (still keep a `dropout` config field, unused with a doc comment).
