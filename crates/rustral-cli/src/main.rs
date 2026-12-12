//! Command-line interface for Rustral Network (`rustral`).

#![forbid(unsafe_code)]

mod chat;
mod completions;
mod convert;
mod data;
mod doctor;
mod posttrain;
mod serve;
mod tokenizer;
mod train;

use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use rustral_model::RustralConfig;
use rustral_tokenizer::RustralTokenizer;
use tracing::warn;
use tracing_subscriber::EnvFilter;

use crate::chat::{run_chat, ChatArgs};
use crate::completions::{run_completions, CompletionsArgs};
use crate::convert::{run_convert, ConvertArgs};
use crate::data::{dispatch_data, DataSubcommand};
use crate::doctor::{run_doctor, DoctorArgs};
use crate::serve::{run_serve, ServeArgs};
use crate::tokenizer::{dispatch_tokenizer, TokenizerSubcommand};
use crate::train::{dispatch_train, run_lora_merge, LoraSubcommand, TrainSubcommand};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum LogLevel {
    Error,
    Warn,
    Info,
    Debug,
    Trace,
}

impl LogLevel {
    fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warn => "warn",
            Self::Info => "info",
            Self::Debug => "debug",
            Self::Trace => "trace",
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "rustral",
    version = version_info(),
    about = "Rustral Network training, inference, conversion, and data utilities"
)]
pub(crate) struct Cli {
    /// Logging verbosity (`error`, `warn`, `info`, `debug`, `trace`).
    #[arg(long, global = true, value_enum)]
    pub log_level: Option<LogLevel>,
    #[command(subcommand)]
    pub command: TopCommand,
}

#[derive(Debug, Subcommand)]
pub(crate) enum TopCommand {
    /// Train a Rustral model (`pretrain`, `sft`, `lora`, `dpo`, `distill`, or `grpo`).
    Train {
        #[command(subcommand)]
        mode: Box<TrainSubcommand>,
    },
    /// LoRA adapter utilities.
    Lora {
        #[command(subcommand)]
        action: LoraSubcommand,
    },
    /// Start the OpenAI-compatible HTTP inference server.
    Serve(ServeArgs),
    /// Interactive terminal chat or one-shot prompt generation (`--prompt`).
    Chat(ChatArgs),
    /// Byte-level BPE tokenizer training and inspection (`train`, `encode`, `decode`).
    Tokenizer {
        #[command(subcommand)]
        action: TokenizerSubcommand,
    },
    /// Dataset format validation and statistics (`stats`).
    Data {
        #[command(subcommand)]
        action: DataSubcommand,
    },
    /// Convert PyTorch `.pth` or HuggingFace checkpoints to Rustral `.safetensors` (or cast dtype).
    Convert(ConvertArgs),
    /// Inspect device availability, dtype support, and run a 1-second matmul benchmark.
    Doctor(DoctorArgs),
    /// Print shell completion scripts (`powershell`, `bash`, `zsh`).
    Completions(CompletionsArgs),
}

fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(err) => {
            let code = err.exit_code();
            let _ = err.print();
            return ExitCode::from(u8::try_from(code).unwrap_or(2));
        }
    };

    init_tracing(cli.log_level);

    if let Err(err) = dispatch(cli.command) {
        eprintln!("error: {}", format_error_one_line(&err));
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn dispatch(command: TopCommand) -> Result<()> {
    match command {
        TopCommand::Train { mode } => dispatch_train(*mode),
        TopCommand::Lora { action } => match action {
            LoraSubcommand::Merge(args) => run_lora_merge(args),
        },
        TopCommand::Serve(args) => run_serve(args),
        TopCommand::Chat(args) => run_chat(args),
        TopCommand::Tokenizer { action } => dispatch_tokenizer(action),
        TopCommand::Data { action } => dispatch_data(action),
        TopCommand::Convert(args) => run_convert(args),
        TopCommand::Doctor(args) => run_doctor(args),
        TopCommand::Completions(args) => run_completions(args),
    }
}

pub(crate) fn version_info() -> &'static str {
    static VERSION: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    VERSION.get_or_init(|| {
        let mut enabled: Vec<&'static str> = Vec::new();
        if cfg!(feature = "cuda") {
            enabled.push("cuda");
        }
        if cfg!(feature = "metal") {
            enabled.push("metal");
        }
        if cfg!(feature = "mkl") {
            enabled.push("mkl");
        }
        let feats = if enabled.is_empty() {
            "none".to_owned()
        } else {
            enabled.join(",")
        };
        format!(
            "{} (features: {}; cuda={}, metal={}, mkl={})",
            env!("CARGO_PKG_VERSION"),
            feats,
            cfg!(feature = "cuda"),
            cfg!(feature = "metal"),
            cfg!(feature = "mkl")
        )
    })
}

fn init_tracing(level: Option<LogLevel>) {
    let filter = match level {
        Some(lvl) => EnvFilter::new(lvl.as_str()),
        None => EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
    };
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .with_writer(std::io::stderr)
        .try_init();
}

fn format_error_one_line(err: &anyhow::Error) -> String {
    let mut parts: Vec<String> = Vec::new();
    for cause in err.chain() {
        let single = cause
            .to_string()
            .replace(['\r', '\n'], " ")
            .trim()
            .to_owned();
        if !single.is_empty() && parts.last().map(String::as_str) != Some(single.as_str()) {
            parts.push(single);
        }
    }
    if parts.is_empty() {
        "command failed".to_owned()
    } else {
        parts.join(": ")
    }
}

pub(crate) fn load_tokenizer(path: &Path) -> Result<Arc<RustralTokenizer>> {
    let tok = if path.is_dir() {
        if path.join("tokenizer_config.json").is_file() {
            RustralTokenizer::from_dir(path)
                .with_context(|| format!("failed to load tokenizer from dir {}", path.display()))?
        } else {
            let file = path.join("tokenizer.json");
            RustralTokenizer::from_file(&file)
                .with_context(|| format!("failed to load tokenizer from file {}", file.display()))?
        }
    } else {
        RustralTokenizer::from_file(path)
            .with_context(|| format!("failed to load tokenizer from file {}", path.display()))?
    };
    Ok(Arc::new(tok))
}

pub(crate) fn load_model_config_file(path: &Path) -> Result<RustralConfig> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read config {}", path.display()))?;
    let val: serde_json::Value = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse JSON config {}", path.display()))?;
    let cfg: RustralConfig = if let Some(inner) = val.get("model_config") {
        serde_json::from_value(inner.clone())
            .with_context(|| format!("failed to parse model_config inside {}", path.display()))?
    } else {
        serde_json::from_value(val)
            .with_context(|| format!("failed to parse RustralConfig from {}", path.display()))?
    };
    cfg.validate()
        .with_context(|| format!("invalid model config in {}", path.display()))?;
    Ok(cfg)
}

pub(crate) fn load_model_config(
    explicit: Option<&Path>,
    weights_path: &Path,
) -> Result<RustralConfig> {
    if let Some(cfg_path) = explicit {
        return load_model_config_file(cfg_path);
    }

    if let Some(parent) = weights_path.parent() {
        let sibling = parent.join("config.json");
        if sibling.is_file() {
            return load_model_config_file(&sibling);
        }
        if let (Some(stem), Some(root)) = (
            weights_path.file_stem().and_then(|s| s.to_str()),
            parent.parent(),
        ) {
            let resume_state = root
                .join("checkpoints")
                .join(format!("{stem}_resume"))
                .join("state.json");
            if resume_state.is_file() {
                return load_model_config_file(&resume_state);
            }
        }
    }

    bail!(
        "no --config supplied and no sibling config.json or resume state.json found for {}",
        weights_path.display()
    )
}

pub(crate) fn install_cancel_handler() -> Arc<AtomicBool> {
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_signal = Arc::clone(&cancel);
    if let Err(err) = ctrlc::set_handler(move || {
        let already = cancel_signal.swap(true, Ordering::SeqCst);
        if !already {
            warn!("Ctrl-C received; will save clean checkpoint at end of current step and exit");
        }
    }) {
        warn!("could not install Ctrl-C handler: {err}");
    }
    cancel
}
