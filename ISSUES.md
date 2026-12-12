# Upstream issues Rustral Network is designed to fix

Source: github.com/jingyaogong/minimind issues (open + closed), reviewed 2026-12-12.
"Fixed by design" = the Rust architecture makes it impossible or the code is built differently; each has a test in this repo.

| Upstream | Problem | Rustral approach | Milestone |
|---|---|---|---|
| #835 | MoE forward does ~3 x num_experts device->host syncs per layer | Sorted-dispatch MoE: one argsort + one host read of expert counts per layer, contiguous per-expert segments | M1 |
| #858 | Router gets no gradient with top-1 (weights normalise to a constant) | Straight-through top-1 weight (1.0 forward, softmax gradient); test asserts nonzero router grads | M1 |
| #887 | SFT right-truncation cuts the assistant reply, labels all -100, silent; later NaN loss in distillation | Labels computed on the full sequence BEFORE truncation; over-long prompts are dropped/counted and reported, never silently trained as empty; loss over zero valid tokens returns 0 (not NaN) | M1, M2 |
| #853 | RL trainers bypass DDP: gradients never all-reduced | No Python DDP wrappers: one gradient-sync code path shared by all trainers (single sync point in the optimizer step) | M5 |
| #846 | Windows: tool execution silently returns None (SIGALRM) + bare `except:` | Cross-platform tool sandbox with thread timeout; all errors are typed `Result`s, never swallowed | M5 |
| #878 | Streaming tool calls appear both in delta.content and delta.tool_calls | Incremental tool-call parser holds back `<tool_call>` text and emits only structured deltas | M4 |
| #856 | No MPS/other-device support, silent CPU fallback, autocast CUDA-only | Explicit `--device` with loud log of the chosen device and dtype; Metal feature gate via candle | M3 |
| #966 | README timing table vs defaults mismatch; VRAM cliff (20x slowdown at the limit) silently | Presets (`--preset`) print epochs/seq-len/tokens-per-step; startup VRAM/throughput estimate + warning when near the limit | M3 |
| #992 | Duplicate FP16 weight exports at every save | One export path; `checkpoints/` keeps resume state only, `out/` keeps weights | M3 |
| #479, #559, #845, #827, #758 | VRAM grows during SFT; GRPO/agent OOM on <=8 GB | Static buffers, no Python allocator fragmentation; chunked log-softmax for GRPO logprobs (never materialise full [B,T,V] twice); gradient checkpointing option | M3, M5 |
| #505, #567 | NaN loss | `loss` guards (zero valid tokens), grad-norm clipping + NaN/inf step skipping with counters in the log | M3 |
| #947, #830, #828, #766, #781 | Python dependency conflicts (numpy/pyarrow/ujson/modelscope/transformers) | Single static binary, `Cargo.lock`, zero Python at train or serve time | all |
| #602 | YaRN `high` clamp differs between versions | Parity-tested against reference table; clamp documented and unit-tested | M1 |
| #112 | Long-context behaviour unclear | YaRN extension is a config switch with a golden test and a long-context smoke test | M1 |
| #790, #880 | Multi-GPU agent training hangs on exit; crashes | Single-process multi-device later; clean shutdown via RAII (no collective left dangling) | M5 |
| #678 | bf16 training request | dtype is a first-class config (f32/bf16/f16) with tests on CPU where supported | M3 |
| #801, #897, #702 | Plug-in MoE variants, looped transformers, gated attention | Block variants behind traits so experiments are additive | M6 |
| #732 | Data pipeline not explained | `rustral data` subcommands document and validate the format; stats report | M2 |
| #620 | Arithmetic ability | Optional synthetic arithmetic SFT generator (`rustral data gen-arith`) | M6 |

Milestones: M1 model, M2 tokenizer+data, M3 pretrain/SFT trainers, M4 inference/server, M5 DPO/distill/RL, M6 extras + benchmarks.
