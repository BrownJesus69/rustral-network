# Design lineage and evidence

Rustral Network is created and maintained by [BrownJesus69](https://github.com/BrownJesus69). It began by re-implementing the small-language-model design in [MiniMind](https://github.com/jingyaogong/minimind) in Rust. Its direction is a Rust toolkit for training, inspecting and serving small models, with explicit error handling, regression tests and measurements that can be checked.

"Inspired by MiniMind" describes that starting point. Rustral retains substantial architectural compatibility with the reference model. Its contributions are in implementation and engineering; this repository does not claim a newly invented transformer architecture or demonstrated improvements in model quality.

## What comes from the reference

- **Model design and conventions:** MiniMind informs the dense/MoE transformer architecture, configuration schema, RoPE/YaRN behavior, tokenizer layout and chat template conventions. Compatibility is intentional; see [configuration](../crates/rustral-model/src/config.rs), [checkpoint conversion](../crates/rustral-model/src/convert.rs), and [chat rendering](../crates/rustral-tokenizer/src/chat.rs).
- **Included assets:** `fixtures/tokenizer.json` and `fixtures/tokenizer_config.json` are taken unchanged from MiniMind. The tensors under `fixtures/dense`, `fixtures/dense_yarn`, `fixtures/moe_k1` and `fixtures/moe_k2` were generated with the reference PyTorch implementation and seeded random weights. These are reference outputs, not Rustral-trained models. See [NOTICE](../NOTICE).
- **Reference tooling:** The Python scripts under [`tools/`](../tools/) generate comparison fixtures and compatibility checks. They are development tools; Rust training and serving do not invoke the Python reference runtime.
- **Problem selection:** MiniMind issue reports informed several reliability changes. [ISSUES.md](../ISSUES.md) records the mapping, evidence and remaining gaps. Its statuses describe Rustral, not the current state of MiniMind or contributions merged into MiniMind.

## Work implemented for Rustral

These entries identify concrete implementation work in this repository. They do not claim invention of the underlying ML algorithms.

| Area | Implementation | Verification and scope |
|---|---|---|
| Rust workspace and unified CLI | [Six workspace crates](../crates/), [CLI entry point](../crates/rustral-cli/src/main.rs) | [CLI workflow tests](../crates/rustral-cli/tests/cli_workflow.rs) exercise tokenization, dataset stats, training and conversion. |
| MoE dispatch and top-1 routing gradients | [Sorted expert dispatch and straight-through routing](../crates/rustral-model/src/mlp.rs) | `sorted_dispatch_matches_naive_reference` in [dispatch tests](../crates/rustral-model/src/mlp_tests.rs); `moe_top1_router_receives_nonzero_gradients_for_every_layer` in [model tests](../crates/rustral-model/src/model.rs). Forward parity alone would not establish gradient correctness. |
| SFT supervision under truncation | [Full-sequence masking and supervision accounting](../crates/rustral-data/src/sft.rs) | [Dataset tests](../crates/rustral-data/tests/datasets.rs) cover partially truncated replies, dropping rows with no supervision, and token-by-token assistant masks. |
| Shared training infrastructure | [Training loop](../crates/rustral-train/src/trainer.rs), [optimizer](../crates/rustral-train/src/optim.rs), [checkpoint persistence](../crates/rustral-train/src/checkpoint.rs) | [Training-loop tests](../crates/rustral-train/tests/train_loop.rs) cover overfitting, resume within 1e-5, nonfinite-gradient handling and cooperative cancellation. Training is single-process; this does not prove distributed correctness. |
| Streaming response handling | [Incremental parser](../crates/rustral-serve/src/tool_parser.rs) | `single_tool_call_all_2way_and_3way_byte_splits_never_leak` and malformed-JSON warning coverage in [parser tests](../crates/rustral-serve/tests/tool_parser_tests.rs); [server tests](../crates/rustral-serve/tests/server_tests.rs) compare streaming and non-streaming behavior. |
| Memory and inference work | [KV cache](../crates/rustral-model/src/kv_cache.rs), [chunked post-training logprobs](../crates/rustral-train/src/logprob.rs), [activation checkpointing](../crates/rustral-model/src/activation_checkpoint.rs) | [Cache tests](../crates/rustral-model/tests/perf_sanity.rs), [logprob tests](../crates/rustral-train/tests/posttrain_dpo_distill.rs), [checkpoint gradient tests](../crates/rustral-model/tests/activation_checkpoint.rs). |
| Differentiable fused CUDA operations | [RMSNorm, QK-norm/RoPE, SwiGLU and cross-entropy](../crates/rustral-model/src/fused/) | Forward/backward tests live alongside the operations; hardware results and commands are in [BENCHMARKS.md](../BENCHMARKS.md) and [CUDA.md](CUDA.md). GPU checks are manual on one machine; CPU CI cannot validate them. |

The [commit history](https://github.com/BrownJesus69/rustral-network/commits/main/) records the development of these changes. Source and tests establish what is implemented and checked; authorship metadata by itself does not establish correctness or originality.

## What the evidence establishes

[Model parity tests](../crates/rustral-model/tests/parity.rs) compare dense, MoE top-1, MoE top-2 and YaRN configurations against the saved reference tensors. Full and incremental logits must differ by less than 1e-4, causal loss by less than 1e-5, and auxiliary loss by less than 1e-6. Greedy token IDs must match exactly. These checks establish compatibility for those fixtures, not every configuration, pretrained checkpoint or device. [Tokenizer tests](../crates/rustral-tokenizer/tests/parity.rs) similarly check saved reference text and token IDs.

[BENCHMARKS.md](../BENCHMARKS.md) reports CPU progression and CUDA measurements with hardware, settings and caveats. The CPU speedups compare Rustral revisions. CUDA fused-on/off measurements compare Rustral configurations. No PyTorch GPU baseline was measured on the same machine; the separate estimate using upstream's reported timing is not a head-to-head benchmark. Those results are not evidence that Rustral is faster than MiniMind.

There has been no real-scale training evaluation establishing model quality, perplexity or task accuracy against MiniMind. Published pretrained MiniMind weights have not been validated end to end. Metal runtime behavior, multi-GPU training, neural reward models and tool-execution sandboxing remain unverified or unimplemented as described in the [README status](../README.md#status-what-is-verified-what-is-not) and [issue tracker](../ISSUES.md).

## Reproduce the CPU checks

From the repository root:

```bash
cargo build --workspace
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
```

These commands use the checked-in fixtures; Python is needed only to regenerate reference data. See [CONTRIBUTING.md](../CONTRIBUTING.md) before changing fixtures. The [Apache-2.0 license](../LICENSE) and [third-party notices](../NOTICE) remain part of the project.
