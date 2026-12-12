//! Prints per-position argmax and last-position logits as JSON for cross-checking against PyTorch.
//! Usage: `cargo run --release -p rustral-model --example logits -- <weights.safetensors> <config.json> <ids.json> [cpu|cuda]`

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use rustral_model::{RustralConfig, RustralModel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        return Err(
            "usage: logits <weights.safetensors> <config.json> <ids.json> [cpu|cuda]".into(),
        );
    }
    let device = match args.get(4).map(String::as_str) {
        Some("cuda") => Device::new_cuda(0)?,
        _ => Device::Cpu,
    };
    let config: RustralConfig = serde_json::from_slice(&std::fs::read(&args[2])?)?;
    let ids: Vec<i64> = serde_json::from_slice(&std::fs::read(&args[3])?)?;
    let bytes = std::fs::read(&args[1])?;
    let vb = VarBuilder::from_buffered_safetensors(bytes, DType::F32, &device)?;
    let model = RustralModel::new(&config, vb)?;
    let input = Tensor::new(ids.as_slice(), &device)?.unsqueeze(0)?;
    let out = model.forward(&input, None, None, false)?;
    let logits = out.logits.squeeze(0)?;
    let argmax: Vec<u32> = logits.argmax(1)?.to_vec1()?;
    let last = logits.get(logits.dim(0)? - 1)?.to_vec1::<f32>()?;
    println!(
        "{}",
        serde_json::json!({ "argmax": argmax, "logits_last": last })
    );
    Ok(())
}
