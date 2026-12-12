# rustral-train

Unified training engine for Rustral Network (`pretrain`, `sft`, and `lora`), built on `candle-core`, `candle-nn`, `rustral-model`, `rustral-data`, and `rustral-tokenizer`.

## Architecture

All three training modes share a single gradient-accumulation, clipping, NaN/inf-guarded optimizer step, and checkpointing code path inside [`TrainLoop`](src/trainer.rs):

- **`optim.rs`**: Own decoupled `AdamW` over sorted `(name, Var)` parameters (`beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`, `weight_decay = 0.01`, `f32` moment buffers `m` and `v`) with full `export_state` / `import_state` so resumed runs continue identically. Includes the reference cosine schedule with linear warmup `get_lr(step, total, lr, warmup_ratio)` and `GradAccumulator` with global L2 norm clipping.
- **`device.rs`**: Explicit `--device auto|cpu|cuda:N|metal` and `--dtype f32|bf16|f16` resolution with startup `device=... dtype=...` logging, unsupported `(device, dtype)` probing before step 1, and GPU-feature fallback warnings.
- **`batch_source.rs`**: Epoch-based `BatchSource` / `EpochBatchIter` abstraction over `PretrainDataset`, `SftDataset`, and tokenizer-free `FixedBatchSource`, preserving exact `EpochSampler` sample cursors for deterministic resume.
- **`checkpoint.rs`**: Atomic, non-duplicating checkpoint exports separating inference weights (`out/<name>.safetensors`) from resumable full-precision training state (`checkpoints/<name>_resume/`).
- **`preset.rs` & `summary.rs`**: Named presets (`tiny`, `mini`, `small`), startup parameter/token/memory summary table (including MoE active parameter counts), 20-step measured tokens/s + ETA reporting, and VRAM-cliff collapse detection (`< 25%` of peak tokens/s).
- **LoRA (`rustral-model/src/lora.rs`)**: Applied to every square linear (`in_features == out_features`, i.e. `q_proj` and `o_proj` at default GQA dimensions), rank `16`, `scaling = alpha / rank` (`alpha` defaults to `rank`), `A ~ N(0, 0.02)`, `B = 0`. During LoRA training base weights are loaded as frozen detached tensors and only `A`/`B` `Var`s are registered in `AdamW`. `save_lora` / `load_lora` serialize `<module>.lora.A.weight`, `<module>.lora.B.weight`, and `<module>.lora.scaling` to safetensors; `merge_lora` / `rustral lora merge` fold `W + scaling * (B @ A)` into plain weights.

## Checkpoint Layout & `--save-dtype`

```text
<out>/
├── out/
│   └── <name>.safetensors          # Inference weights only (dtype from --save-dtype)
└── checkpoints/
    └── <name>_resume/
        ├── state.json              # step, epoch, sampler_position, seed, skipped counters, config
        ├── optimizer.safetensors   # m.<param>, v.<param>, optimizer.step (f32)
        └── weights.safetensors     # Full-precision (f32) trainable weights for exact resume
```

- `--save-dtype` defaults to `f16` (matching compact inference exports). If `f16` conversion is unsupported on the host backend, `resolve_save_dtype` logs a warning and falls back to `f32`.
- Resume files live strictly in `checkpoints/<name>_resume/` with no duplicate copy of `out/<name>.safetensors`.

## Presets

| Preset | Hidden | Layers | Heads (Q / KV) | Max Seq Len | Batch Size | Accum Steps | Epochs | Default Pretrain LR |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `tiny` | 128 | 4 | 4 / 2 | 128 | 8 | 1 | 2 | `5e-4` |
| `mini` | 512 | 8 | 8 / 2 | 512 | 32 | 8 | 2 | `5e-4` |
| `small` | 768 | 16 | 8 / 2 | 512 | 16 | 8 | 2 | `3e-4` |

## Upstream Issues Addressed

Mapping to [`ISSUES.md`](../../ISSUES.md):

| Upstream Issue | Upstream Problem | Rustral Design |
|---|---|---|
| `#505`, `#567` | Uncaught `NaN` / `Inf` loss or exploding gradients corrupting model weights silently | Pre-backward finite loss check + global-norm clipping (default `1.0`) + NaN/inf step skipping with `skipped_steps` counter and warning per bad step; aborts cleanly with `TrainError::TooManySkippedSteps` after `N` consecutive skips (default `20`). Combined with `causal_lm_loss` returning finite `0.0` on all-ignored batches. |
| `#856` | Silent CPU fallback when GPU unavailable; CUDA-only autocast; no Metal support | Explicit `--device auto\|cpu\|cuda:N\|metal` always logs `device=... dtype=...` at startup; warns loudly if `auto` falls back to CPU while `cuda` or `metal` features are compiled in; explicit unsupported GPU/dtype combos fail fast with typed errors. |
| `#966` | README timing vs default hyperparameter mismatch; silent 20x slowdown at VRAM cliff | Documented `--preset tiny\|mini\|small` defaults + startup summary table (total & MoE active params, tokens/opt-step, total steps, epochs, seq len, dtype, device); logs measured tokens/s and run ETA after 20 steps, and emits a `WARNING` whenever tokens/s drops below 25% of peak observed speed. |
| `#992` | Duplicate FP16 weight exports written on every checkpoint save | Single inference weight export at `out/<name>.safetensors`; `checkpoints/<name>_resume/` stores only `state.json`, `optimizer.safetensors`, and full-precision `weights.safetensors` with no duplicate of the `out/` file. |
| `#678` | First-class `bf16` (and `f16`/`f32`) precision selection | `--dtype f32\|bf16\|f16` and `--save-dtype f32\|bf16\|f16` are first-class typed options validated on the active device at startup; `AdamW` keeps moment buffers (`m`, `v`) and gradient accumulation in `f32` for stability. |

## CLI Usage

```bash
# Pretrain
rustral train pretrain --data pretrain.jsonl --tokenizer ./tokenizer --out ./run --preset tiny --device cpu --dtype f32

# Full SFT with resume
rustral train sft --data sft.jsonl --tokenizer ./tokenizer --out ./run --from-weight ./run/out/pretrain_128.safetensors --resume

# LoRA fine-tuning + merge
rustral train lora --data sft.jsonl --tokenizer ./tokenizer --out ./run --from-weight ./run/out/pretrain_128.safetensors --lora-rank 16
rustral lora merge --base ./run/out/pretrain_128.safetensors --lora ./run/out/lora_128.safetensors --out ./run/out/merged_128.safetensors
```

## Features

- Default: CPU backend.
- `cuda`: forwards `candle-core/cuda`, `candle-nn/cuda`, and `rustral-model/cuda`.
- `metal`: forwards `candle-core/metal` and `candle-nn/metal`.
