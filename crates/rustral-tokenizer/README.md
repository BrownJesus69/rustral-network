# rustral-tokenizer

Byte-level BPE tokenizer, chat template renderer, and BPE trainer for Rustral Network.

## Features

- Loads Hugging Face `tokenizer.json` and `tokenizer_config.json` via `RustralTokenizer::from_file` and `RustralTokenizer::from_dir` using pure-Rust `tokenizers` (`fancy-regex`, no C compiler required on Windows).
- Renders the reference chat template byte-for-byte via `RustralTokenizer::apply_chat_template` (including system messages, multi-turn conversations, `<think>` / `reasoning_content`, tool definitions, tool calls, tool responses, and generation prompts) and supports custom Jinja templates through `minijinja` + `minijinja-contrib` (`pycompat` + Python-compatible `tojson`).
- Trains byte-level BPE tokenizers via `train::train_bpe` / `train::train_bpe_with_options`, preserving special token ID order (`<|endoftext|>=0`, `<|im_start|>=1`, `<|im_end|>=2`) and writing both `tokenizer.json` and `tokenizer_config.json`.

## Testing

```bash
cargo test -p rustral-tokenizer
```
