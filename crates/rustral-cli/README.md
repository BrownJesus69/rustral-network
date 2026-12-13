# rustral-cli

The `rustral` command line tool from [Rustral Network](https://github.com/BrownJesus69/rustral-network): a Rust toolkit for training and serving small language models, inspired by [MiniMind](https://github.com/jingyaogong/minimind) and built on `candle`.

## Install

```bash
cargo install rustral-cli
rustral --version
rustral doctor    # compiled features, device availability, dtype support, CPU matmul speed
```

Requires Rust >= 1.80. This installs the CPU build. The optional `cuda` and `metal` cargo features need a source checkout and the matching toolchain; see [`docs/CUDA.md`](https://github.com/BrownJesus69/rustral-network/blob/main/docs/CUDA.md). CUDA has been verified on one machine only and Metal has never been run.

## Commands

| Command | Purpose |
|---|---|
| `rustral tokenizer train / encode / decode` | Byte-level BPE tokenizer training and inspection |
| `rustral data stats` | Validate dataset format and report supervision statistics |
| `rustral train pretrain / sft / lora / dpo / distill / grpo` | Trainers with resumable checkpoints |
| `rustral lora merge` | Merge a LoRA adapter into standalone weights |
| `rustral convert` | Convert upstream MiniMind `.pth` or Hugging Face checkpoints to `.safetensors` |
| `rustral chat` | Interactive terminal chat or one-shot `--prompt` |
| `rustral serve` | OpenAI-compatible HTTP server |
| `rustral completions` | Shell completions for PowerShell, bash and zsh |

Run `rustral <command> --help` for the options. A complete end-to-end walkthrough is in the [project README](https://github.com/BrownJesus69/rustral-network#quick-start-end-to-end-workflow).

## Know before you rely on it

- `rustral serve` has no authentication and binds `127.0.0.1` by default. Do not expose it to untrusted networks.
- No real-scale training run has been done, so there are no quality numbers against MiniMind.
- The status of every verified and unverified claim is in the [project README](https://github.com/BrownJesus69/rustral-network#status-what-is-verified-what-is-not).

## Libraries

The same functionality is available as separate crates: [`rustral-model`](https://crates.io/crates/rustral-model), [`rustral-tokenizer`](https://crates.io/crates/rustral-tokenizer), [`rustral-data`](https://crates.io/crates/rustral-data), [`rustral-train`](https://crates.io/crates/rustral-train) and [`rustral-serve`](https://crates.io/crates/rustral-serve).

## License

Apache-2.0. See the [`NOTICE`](https://github.com/BrownJesus69/rustral-network/blob/main/NOTICE) for MiniMind attribution.
