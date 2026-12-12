# rustral-data

Streaming JSONL indexing, pretraining and SFT datasets, safe SFT label masking, deterministic epoch sampling, and CPU tensor collation for Rustral Network.

## Features

- **`JsonlIndex`**: Builds a byte-offset index (with optional `<file>.idx` sidecar cache validated by size and mtime) for random access to multi-gigabyte JSONL files without loading them into memory; reports 1-based line numbers on malformed JSON or UTF-8 lines.
- **`PretrainDataset` / `PretrainLoader`**: Emits `[bos, tokens..., eos, pad...]` sequences with `-100` loss masking on padding tokens.
- **`SftDataset` / `SftLoader`**: Mirrors reference chat preprocessing (seeded system prompt insertion), chat template rendering, and postprocessing (seeded/overridable empty `<think>` removal). Computes assistant supervision labels on the full untruncated token sequence before right-truncating to `max_len`, dropping samples with zero remaining supervised tokens (`dropped_no_supervision`) and tracking counts in `DatasetStats`.
- **`Batch`, `Collator`, `EpochSampler`**: Collates CPU `I64` tensors of shape `[B, T]` via `candle-core` and supports seeded epoch shuffling with `skip_batches(n)` resume.

## Testing

```bash
cargo test -p rustral-data
```
