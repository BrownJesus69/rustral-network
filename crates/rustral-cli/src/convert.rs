//! Checkpoint conversion subcommand (`rustral convert`).

use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use candle_core::DType;
use clap::{ArgGroup, Args};
use rustral_model::{
    convert_hf_to_safetensors, convert_pth_to_safetensors, convert_safetensors, ConvertOptions,
    RustralConfig,
};

use crate::load_model_config_file;

/// Arguments for `rustral convert`.
#[derive(Debug, Args)]
#[command(
    group(
        ArgGroup::new("source")
            .required(true)
            .args(["from_pth", "from_hf", "from_safetensors"])
    ),
    group(
        ArgGroup::new("dtype_cast")
            .required(false)
            .args(["to_f16", "to_bf16", "to_f32"])
    )
)]
pub(crate) struct ConvertArgs {
    /// Convert from an upstream PyTorch `.pth` checkpoint.
    #[arg(long)]
    pub from_pth: Option<PathBuf>,
    /// Convert from a HuggingFace model directory (`model.safetensors` / sharded) or safetensors file.
    #[arg(long)]
    pub from_hf: Option<PathBuf>,
    /// Normalize or cast an existing `.safetensors` file directly.
    #[arg(long, alias = "input")]
    pub from_safetensors: Option<PathBuf>,
    /// Optional model `config.json` (used for shape validation and tied-embedding handling;
    /// auto-detected from `<DIR>/config.json` when using `--from-hf`).
    #[arg(long)]
    pub config: Option<PathBuf>,
    /// Output `.safetensors` path.
    #[arg(long)]
    pub out: PathBuf,
    /// Convert floating-point weights to IEEE FP16 (`f16`).
    #[arg(long, default_value_t = false)]
    pub to_f16: bool,
    /// Convert floating-point weights to BFloat16 (`bf16`).
    #[arg(long, default_value_t = false)]
    pub to_bf16: bool,
    /// Convert floating-point weights to FP32 (`f32`).
    #[arg(long, default_value_t = false)]
    pub to_f32: bool,
    /// Optional top-level dictionary key inside a `.pth` archive (e.g. `model`, `state_dict`).
    #[arg(long)]
    pub pth_key: Option<String>,
}

pub(crate) fn run_convert(args: ConvertArgs) -> Result<()> {
    let target_dtype = if args.to_f16 {
        Some(DType::F16)
    } else if args.to_bf16 {
        Some(DType::BF16)
    } else if args.to_f32 {
        Some(DType::F32)
    } else {
        None
    };

    let config = resolve_convert_config(&args)?;
    let opts = ConvertOptions {
        target_dtype,
        pth_key: args.pth_key.clone(),
    };

    let report = if let Some(pth) = args.from_pth.as_deref() {
        convert_pth_to_safetensors(pth, config.as_ref(), &args.out, &opts)
            .with_context(|| format!("failed to convert PyTorch checkpoint {}", pth.display()))?
    } else if let Some(hf) = args.from_hf.as_deref() {
        convert_hf_to_safetensors(hf, config.as_ref(), &args.out, &opts)
            .with_context(|| format!("failed to convert HuggingFace model {}", hf.display()))?
    } else if let Some(st) = args.from_safetensors.as_deref() {
        convert_safetensors(st, config.as_ref(), &args.out, &opts)
            .with_context(|| format!("failed to convert safetensors {}", st.display()))?
    } else {
        bail!("one of --from-pth, --from-hf, or --from-safetensors is required");
    };

    println!(
        "converted: tensors={} elements={} dtype={} stripped_prefixes={} dropped_buffers={} unpacked_moe_layers={} tied_lm_head_dropped={} tied_lm_head_synthesized={} out={}",
        report.tensor_count,
        report.total_elements,
        report.output_dtype,
        report.stripped_prefixes,
        report.dropped_buffers.len(),
        report.unpacked_moe_layers,
        report.tied_lm_head_dropped,
        report.tied_lm_head_synthesized,
        args.out.display()
    );
    Ok(())
}

fn resolve_convert_config(args: &ConvertArgs) -> Result<Option<RustralConfig>> {
    if let Some(cfg_path) = args.config.as_deref() {
        return Ok(Some(load_model_config_file(cfg_path)?));
    }
    if let Some(hf_dir) = args.from_hf.as_deref() {
        let candidate = if hf_dir.is_dir() {
            hf_dir.join("config.json")
        } else {
            hf_dir
                .parent()
                .map(|p| p.join("config.json"))
                .unwrap_or_default()
        };
        if candidate.is_file() {
            return Ok(Some(load_model_config_file(&candidate)?));
        }
    }
    Ok(None)
}
