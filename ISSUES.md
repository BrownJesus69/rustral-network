# Upstream issues Rustral Network is designed to fix

Source: github.com/jingyaogong/minimind issues (open + closed), reviewed 2026-12-12. Status audited against this repo on 2026-12-14.

Status key:
- **done**: implemented, with the named test or source file as evidence.
- **partial**: part of the fix exists; the gap is stated.
- **n/a**: the problem cannot occur here because the feature it concerns does not exist (yet).
- **planned**: not implemented. Listed so the intent is visible, not as a claim.

| Upstream | Problem | Rustral approach | Status | Evidence / gap | Milestone |
|---|---|---|---|---|---|
| #835 | MoE forward does ~3 x num_experts device->host syncs per layer | Sorted-dispatch MoE: one argsort + one host read of expert counts per layer, contiguous per-expert segments | done | `sorted_dispatch_matches_naive_reference` (rustral-model) | M1 |
| #858 | Router gets no gradient with top-1 (weights normalise to a constant) | Straight-through top-1 weight (1.0 forward, softmax gradient) | done | `moe_top1_router_receives_nonzero_gradients_for_every_layer` | M1 |
| #887 | SFT right-truncation cuts the assistant reply, labels all -100, silent; later NaN loss in distillation | Labels computed on the full sequence BEFORE truncation; samples with no supervision are dropped and counted, never trained as empty; loss over zero valid tokens returns 0 (not NaN) | done | `sft_keeps_partially_truncated_reply_and_counts_truncated`, `sft_drops_no_supervision_samples_and_never_emits_all_ignore_rows`, `all_ignored_labels_returns_zero_and_finite_backward`, `distillation_kl_zero_when_equal_and_empty_supervision_is_finite_zero` | M1, M2 |
| #853 | RL trainers bypass DDP: gradients never all-reduced | One trainer code path shared by all objectives. There is no distributed training, so there is no all-reduce to bypass | n/a | Single-process only; a gradient-sync design is needed if multi-device training is ever added | M5 |
| #846 | Windows: tool execution silently returns None (SIGALRM) + bare `except:` | All errors are typed `Result`s, never swallowed | partial | Typed errors done. A cross-platform tool-execution sandbox with a thread timeout is NOT implemented; GRPO ships rule-based rewards only (`builtin_rule_based_rewards_work_and_select_by_name`) | M5 |
| #878 | Streaming tool calls appear both in delta.content and delta.tool_calls | Incremental tool-call parser holds back `<tool_call>` text and emits only structured deltas | done | `single_tool_call_all_2way_and_3way_byte_splits_never_leak`, `scripted_stream_and_non_stream_match_for_think_and_tool_calls`, `malformed_json_in_tool_call_falls_back_to_content_and_logs_warning` | M4 |
| #856 | No MPS/other-device support, silent CPU fallback, autocast CUDA-only | Explicit `--device` with a loud log of the chosen device and dtype; Metal behind a cargo feature via candle | partial | Device/dtype summary tested (`device_resolution_and_summary_cover_errors_and_moe_params`). CUDA verified on one machine; Metal compiles behind a feature but has never been run | M3 |
| #966 | README timing table vs defaults mismatch; VRAM cliff (20x slowdown at the limit) silently | Presets (`--preset`) print epochs/seq-len/tokens-per-step; startup run summary plus throughput / VRAM-cliff monitoring | done | `crates/rustral-train/src/summary.rs`, `preset.rs`; the cliff itself is documented in `BENCHMARKS.md`. No dedicated automated test of the warning | M3 |
| #992 | Duplicate FP16 weight exports at every save | One export path; `checkpoints/` keeps resume state only, `out/` keeps weights | done | `crates/rustral-train/src/checkpoint.rs` module docs; `cooperative_cancel_saves_clean_checkpoint_and_exits`, `resume_exactness_matches_uninterrupted_run_within_1e5` | M3 |
| #479, #559, #845, #827, #758 | VRAM grows during SFT; GRPO/agent OOM on <=8 GB | Chunked log-softmax for post-training logprobs (never materialise full [B,T,V] twice); optional activation checkpointing | partial | `token_logprobs_matches_naive_values_grads_and_bounds_peak_memory`, `checkpoint_cpu_parameter_gradients_match`. Not tested on <=8 GB GPUs | M3, M5 |
| #505, #567 | NaN loss | Zero-valid-token loss guard; grad-norm clipping and NaN/inf step skipping with counters in the log | done | `all_ignored_labels_returns_zero_and_finite_backward`, `nan_guard_skips_bad_step_preserves_weights_and_continues` | M3 |
| #947, #830, #828, #766, #781 | Python dependency conflicts (numpy/pyarrow/ujson/modelscope/transformers) | Single Rust binary, `Cargo.lock`, no Python at train or serve time (Python is used only by `tools/` to regenerate test fixtures) | done | By construction; CI builds and tests with `cargo` only | all |
| #602 | YaRN `high` clamp differs between versions | Parity-tested against reference outputs | done | `parity_dense_yarn_and_differs_from_dense` | M1 |
| #112 | Long-context behaviour unclear | YaRN extension is a config switch with a golden test | partial | Golden parity test exists; there is no long-context smoke test | M1 |
| #790, #880 | Multi-GPU agent training hangs on exit; crashes | Clean shutdown via cooperative cancel and RAII | partial | `cooperative_cancel_saves_clean_checkpoint_and_exits`. There is no multi-GPU support, so the multi-GPU hang cannot occur but is also not solved | M5 |
| #678 | bf16 training request | dtype is a first-class config (f32/bf16/f16) | done | `mixed_precision_bf16_loss_within_2_percent_of_f32`, `mixed_precision_tiny_step_moves_f32_master_weights_below_bf16_ulp` | M3 |
| #801, #897, #702 | Plug-in MoE variants, looped transformers, gated attention | Block variants behind traits so experiments are additive | planned | Not implemented; no variant traits exist in `rustral-model` | M6 |
| #732 | Data pipeline not explained | `rustral data stats` documents and validates the format and reports supervision stats | done | `cli_data_stats_reports_dropped_no_supervision_and_malformed_lines` | M2 |
| #620 | Arithmetic ability | Optional synthetic arithmetic SFT generator (`rustral data gen-arith`) | planned | Not implemented; the `data` command only has `stats` | M6 |

Milestones: M1 model, M2 tokenizer+data, M3 pretrain/SFT trainers, M4 inference/server, M5 DPO/distill/RL, M6 extras + benchmarks.
