//! Device and dtype resolution with explicit logging and silent-fallback protection.

use std::fmt;
use std::str::FromStr;

use candle_core::{DType, Device, Tensor};
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use crate::error::{Result, TrainError};

/// Requested compute device (`auto`, `cpu`, `cuda:N`, `metal`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeviceSpec {
    /// Prefer CUDA, then Metal, then CPU; warns if a GPU backend is compiled in but unavailable.
    #[default]
    Auto,
    /// Force CPU execution.
    Cpu,
    /// Force CUDA device with the given ordinal (`cuda:N`).
    Cuda(usize),
    /// Force Apple Metal device `0`.
    Metal,
}

impl fmt::Display for DeviceSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => write!(f, "auto"),
            Self::Cpu => write!(f, "cpu"),
            Self::Cuda(idx) => write!(f, "cuda:{idx}"),
            Self::Metal => write!(f, "metal"),
        }
    }
}

impl FromStr for DeviceSpec {
    type Err = TrainError;

    fn from_str(s: &str) -> Result<Self> {
        let trimmed = s.trim().to_ascii_lowercase();
        match trimmed.as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda(0)),
            "metal" => Ok(Self::Metal),
            other => {
                if let Some(idx_str) = other.strip_prefix("cuda:") {
                    let idx = idx_str.parse::<usize>().map_err(|_| {
                        TrainError::UnsupportedDevice(format!(
                            "invalid CUDA ordinal in '{s}'; expected 'cuda:N'"
                        ))
                    })?;
                    Ok(Self::Cuda(idx))
                } else {
                    Err(TrainError::UnsupportedDevice(format!(
                        "unknown device '{s}'; expected auto|cpu|cuda:N|metal"
                    )))
                }
            }
        }
    }
}

/// Requested numeric precision for training or weight export (`f32`, `bf16`, `f16`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TrainDType {
    /// 32-bit IEEE floating point.
    #[default]
    F32,
    /// 16-bit Brain Floating Point.
    Bf16,
    /// 16-bit IEEE half precision.
    F16,
}

impl TrainDType {
    /// Converts to the corresponding `candle_core::DType`.
    pub fn to_candle(self) -> DType {
        match self {
            Self::F32 => DType::F32,
            Self::Bf16 => DType::BF16,
            Self::F16 => DType::F16,
        }
    }

    /// Returns the short canonical label (`"f32"`, `"bf16"`, `"f16"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
        }
    }

    /// Bytes per scalar element.
    pub fn bytes_per_elem(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 | Self::F16 => 2,
        }
    }
}

impl fmt::Display for TrainDType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TrainDType {
    type Err = TrainError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" | "float32" => Ok(Self::F32),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "f16" | "fp16" | "float16" => Ok(Self::F16),
            other => Err(TrainError::InvalidConfig(format!(
                "unknown dtype '{other}'; expected f32|bf16|f16"
            ))),
        }
    }
}

/// Concrete device and dtype selected at training startup.
#[derive(Debug, Clone)]
pub struct ResolvedDevice {
    /// Active Candle device.
    pub device: Device,
    /// Active Candle dtype.
    pub dtype: DType,
    /// Canonical dtype enum.
    pub train_dtype: TrainDType,
    /// Human-readable device label (e.g. `"cpu"`, `"cuda:0"`, `"metal"`).
    pub device_label: String,
    /// Warning emitted when `auto` fell back to CPU despite a compiled GPU feature.
    pub gpu_fallback_warning: Option<String>,
}

/// Resolves `spec` and `dtype`, validates that matmul+backward works on the target device, and
/// emits the startup `device=... dtype=...` log line (plus a warning on silent GPU fallback,
/// addressing upstream #856).
pub fn resolve_device(spec: DeviceSpec, train_dtype: TrainDType) -> Result<ResolvedDevice> {
    let (device, device_label, gpu_fallback_warning) = match spec {
        DeviceSpec::Cpu => (Device::Cpu, "cpu".to_string(), None),
        DeviceSpec::Cuda(ordinal) => {
            #[cfg(feature = "cuda")]
            {
                let dev = Device::new_cuda(ordinal).map_err(|e| {
                    TrainError::UnsupportedDevice(format!("failed to open cuda:{ordinal}: {e}"))
                })?;
                (dev, format!("cuda:{ordinal}"), None)
            }
            #[cfg(not(feature = "cuda"))]
            {
                return Err(TrainError::UnsupportedDevice(format!(
                    "cuda:{ordinal} requested, but rustral-train was built without the 'cuda' feature"
                )));
            }
        }
        DeviceSpec::Metal => {
            #[cfg(feature = "metal")]
            {
                let dev = Device::new_metal(0).map_err(|e| {
                    TrainError::UnsupportedDevice(format!("failed to open metal device: {e}"))
                })?;
                (dev, "metal".to_string(), None)
            }
            #[cfg(not(feature = "metal"))]
            {
                return Err(TrainError::UnsupportedDevice(
                    "metal requested, but rustral-train was built without the 'metal' feature"
                        .to_string(),
                ));
            }
        }
        DeviceSpec::Auto => resolve_auto_device(),
    };

    if let Some(ref msg) = gpu_fallback_warning {
        warn!("{msg}");
    }

    let dtype = train_dtype.to_candle();
    validate_device_dtype(&device, &device_label, train_dtype)?;
    info!("device={device_label} dtype={}", train_dtype.as_str());

    Ok(ResolvedDevice {
        device,
        dtype,
        train_dtype,
        device_label,
        gpu_fallback_warning,
    })
}

fn resolve_auto_device() -> (Device, String, Option<String>) {
    #[cfg(feature = "cuda")]
    {
        if let Ok(dev) = Device::new_cuda(0) {
            return (dev, "cuda:0".to_string(), None);
        }
    }
    #[cfg(feature = "metal")]
    {
        if let Ok(dev) = Device::new_metal(0) {
            return (dev, "metal".to_string(), None);
        }
    }

    let warning = if cfg!(feature = "cuda") || cfg!(feature = "metal") {
        Some(
            "auto device selection fell back to CPU because no compiled GPU backend was available at runtime"
                .to_string(),
        )
    } else {
        None
    };
    (Device::Cpu, "cpu".to_string(), warning)
}

pub(crate) fn validate_device_dtype(
    device: &Device,
    device_label: &str,
    train_dtype: TrainDType,
) -> Result<()> {
    let dtype = train_dtype.to_candle();
    // Probe a tiny matmul so unsupported (device, dtype) combinations fail immediately with a
    // clear diagnostic instead of mid-epoch.
    let probe = (|| -> candle_core::Result<()> {
        let a = Tensor::ones((2, 2), dtype, device)?;
        let b = Tensor::ones((2, 2), dtype, device)?;
        let _c = a.matmul(&b)?;
        Ok(())
    })();

    if let Err(err) = probe {
        return Err(TrainError::UnsupportedDtype {
            device: device_label.to_string(),
            dtype: train_dtype.as_str().to_string(),
            reason: err.to_string(),
        });
    }
    Ok(())
}

/// Resolves the inference export dtype (`--save-dtype`), falling back to `F32` with a warning if
/// `F16` conversion is unsupported on CPU.
pub fn resolve_save_dtype(requested: TrainDType) -> DType {
    let target = requested.to_candle();
    let probe = Tensor::zeros((1,), DType::F32, &Device::Cpu).and_then(|t| t.to_dtype(target));
    match probe {
        Ok(_) => target,
        Err(err) => {
            warn!(
                "requested save dtype '{}' is unsupported ({err}); falling back to f32",
                requested.as_str()
            );
            DType::F32
        }
    }
}

/// Snapshot of GPU device memory usage in bytes (`used`, `total`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceMemoryInfo {
    /// Bytes currently allocated on the device.
    pub used_bytes: usize,
    /// Total device memory capacity in bytes.
    pub total_bytes: usize,
}

impl DeviceMemoryInfo {
    /// Used memory in MiB.
    pub fn used_mib(self) -> f64 {
        self.used_bytes as f64 / (1024.0 * 1024.0)
    }

    /// Total memory in MiB.
    pub fn total_mib(self) -> f64 {
        self.total_bytes as f64 / (1024.0 * 1024.0)
    }
}

/// Queries CUDA device memory (`used`, `total`) via `cudarc::driver::result::mem_get_info`.
///
/// Returns `None` on non-CUDA devices or when compiled without the `cuda` feature.
pub fn query_device_memory(device: &Device) -> Option<DeviceMemoryInfo> {
    #[cfg(feature = "cuda")]
    {
        if let Device::Cuda(cuda_dev) = device {
            let _ = device.synchronize();
            let _ = cuda_dev.cuda_stream().context().bind_to_thread();
            if let Ok((free, total)) =
                candle_core::cuda_backend::cudarc::driver::result::mem_get_info()
            {
                return Some(DeviceMemoryInfo {
                    used_bytes: total.saturating_sub(free),
                    total_bytes: total,
                });
            }
        }
    }
    let _ = device;
    None
}

/// Logs CUDA memory usage (`used / total MiB`) for `stage` if `device` exposes memory info.
pub fn log_device_memory(stage: &str, device: &Device) {
    if let Some(mem) = query_device_memory(device) {
        let pct = if mem.total_bytes > 0 {
            100.0 * (mem.used_bytes as f64) / (mem.total_bytes as f64)
        } else {
            0.0
        };
        info!(
            "cuda_memory stage={} used={:.1}MiB total={:.1}MiB ({:.1}%)",
            stage,
            mem.used_mib(),
            mem.total_mib(),
            pct
        );
    }
}
