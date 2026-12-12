//! System diagnostics and matmul micro-benchmark (`rustral doctor`).

use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use clap::Args;
use rustral_train::{resolve_device, DeviceSpec, TrainDType};

use crate::version_info;

/// Arguments for `rustral doctor`.
#[derive(Debug, Args)]
pub(crate) struct DoctorArgs {
    /// Device to probe for dtype support and run the matmul micro-benchmark (`auto`, `cpu`, `cuda:N`, `metal`).
    #[arg(long, default_value = "auto")]
    pub device: DeviceSpec,
    /// Duration of the matmul micro-benchmark in milliseconds (default `1000`).
    #[arg(long, default_value_t = 1000)]
    pub bench_ms: u64,
    /// Square matrix dimension N for the `NxN` f32 matmul micro-benchmark (default `256`).
    #[arg(long, default_value_t = 256)]
    pub matmul_size: usize,
}

pub(crate) fn run_doctor(args: DoctorArgs) -> Result<()> {
    println!("rustral {}", version_info());
    println!(
        "os={} arch={}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );

    let threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    println!("devices:");
    println!("  cpu: available (logical_threads={threads})");
    println!("  cuda: {}", probe_cuda_status());
    println!("  metal: {}", probe_metal_status());
    println!(
        "  mkl: {}",
        if cfg!(feature = "mkl") {
            "compiled"
        } else {
            "not compiled (enable --features mkl)"
        }
    );

    let resolved = resolve_device(args.device, TrainDType::F32)
        .with_context(|| format!("failed to initialize device '{}'", args.device))?;
    println!("active_device={}", resolved.device_label);

    println!("dtype_support (on {}):", resolved.device_label);
    for (label, dt) in [
        ("f32", DType::F32),
        ("bf16", DType::BF16),
        ("f16", DType::F16),
    ] {
        match probe_dtype(&resolved.device, dt) {
            Ok(()) => println!("  {label}: supported"),
            Err(reason) => println!("  {label}: unsupported ({reason})"),
        }
    }

    let n = args.matmul_size.max(16);
    let target = Duration::from_millis(args.bench_ms.max(10));
    let (iters, elapsed, gflops) = bench_matmul_f32(&resolved.device, n, target)?;
    println!(
        "matmul_bench: {n}x{n} f32 iters={iters} elapsed={:.3}s throughput={gflops:.2} GFLOPS",
        elapsed.as_secs_f64()
    );

    Ok(())
}

fn probe_cuda_status() -> String {
    #[cfg(feature = "cuda")]
    {
        match Device::new_cuda(0) {
            Ok(_) => "available (cuda:0)".to_owned(),
            Err(err) => format!("compiled but unavailable ({err})"),
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        "not compiled (enable --features cuda)".to_owned()
    }
}

fn probe_metal_status() -> String {
    #[cfg(feature = "metal")]
    {
        match Device::new_metal(0) {
            Ok(_) => "available (metal:0)".to_owned(),
            Err(err) => format!("compiled but unavailable ({err})"),
        }
    }
    #[cfg(not(feature = "metal"))]
    {
        "not compiled (enable --features metal)".to_owned()
    }
}

fn probe_dtype(device: &Device, dtype: DType) -> std::result::Result<(), String> {
    let probe = (|| -> candle_core::Result<()> {
        let a = Tensor::ones((4, 4), dtype, device)?;
        let b = Tensor::ones((4, 4), dtype, device)?;
        let c = a.matmul(&b)?;
        let _ = c.to_dtype(DType::F32)?;
        Ok(())
    })();
    probe.map_err(|e| e.to_string())
}

fn bench_matmul_f32(device: &Device, n: usize, target: Duration) -> Result<(u64, Duration, f64)> {
    let a = Tensor::ones((n, n), DType::F32, device).context("allocating benchmark matrix A")?;
    let b = Tensor::ones((n, n), DType::F32, device).context("allocating benchmark matrix B")?;

    // Warmup iteration before timing.
    let _ = a.matmul(&b).context("warmup matmul failed")?;

    let start = Instant::now();
    let mut iters: u64 = 0;
    loop {
        let c = a.matmul(&b).context("benchmark matmul failed")?;
        // Read one scalar back on non-CPU backends so GPU kernels actually complete.
        if !matches!(device, Device::Cpu) {
            let _ = c.get(0)?.get(0)?.to_scalar::<f32>()?;
        }
        iters += 1;
        if start.elapsed() >= target {
            break;
        }
    }
    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64().max(1e-9);
    let nf = n as f64;
    let flops_per_iter = 2.0 * nf * nf * nf;
    let gflops = (iters as f64 * flops_per_iter) / (secs * 1e9);
    Ok((iters, elapsed, gflops))
}
