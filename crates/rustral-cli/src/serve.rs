//! OpenAI-compatible HTTP server subcommand (`rustral serve`).

use std::path::PathBuf;
use std::sync::Mutex;

use anyhow::{Context, Result};
use clap::Args;
use rustral_serve::ServeConfig;
use rustral_train::{resolve_device, DeviceSpec, TrainDType};
use tokio::sync::oneshot;
use tracing::{info, warn};

/// Arguments for `rustral serve`.
#[derive(Debug, Args)]
pub(crate) struct ServeArgs {
    /// Model `.safetensors` weights file.
    #[arg(long)]
    pub weights: PathBuf,
    /// Model `config.json` file.
    #[arg(long)]
    pub config: PathBuf,
    /// Tokenizer directory or `tokenizer.json` file.
    #[arg(long)]
    pub tokenizer: PathBuf,
    /// Bind host/IP address (default `127.0.0.1`).
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    /// Bind TCP port (default `8998`).
    #[arg(long, default_value_t = 8998)]
    pub port: u16,
    /// Maximum number of queued inference requests (default `64`).
    #[arg(long, default_value_t = 64)]
    pub max_queue: usize,
    /// Default `max_tokens` when omitted by a client request (default `512`).
    #[arg(long, default_value_t = 512)]
    pub default_max_tokens: usize,
    /// Compute device (`auto`, `cpu`, `cuda:N`, `metal`).
    #[arg(long, default_value = "auto")]
    pub device: DeviceSpec,
}

pub(crate) fn run_serve(args: ServeArgs) -> Result<()> {
    let resolved = resolve_device(args.device, TrainDType::F32)
        .with_context(|| format!("failed to resolve device '{}'", args.device))?;

    let serve_cfg = ServeConfig {
        weights: args.weights,
        config: args.config,
        tokenizer_dir: args.tokenizer,
        host: args.host,
        port: args.port,
        max_queue: args.max_queue,
        default_max_tokens: args.default_max_tokens,
        device: resolved.device,
    };

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("failed to initialize async runtime for server")?;

    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let tx_slot = Mutex::new(Some(shutdown_tx));
    if let Err(err) = ctrlc::set_handler(move || {
        if let Ok(mut guard) = tx_slot.lock() {
            if let Some(tx) = guard.take() {
                let _ = tx.send(());
            }
        }
    }) {
        warn!("could not install shutdown signal handler: {err}");
    }

    rt.block_on(async move {
        tokio::select! {
            res = rustral_serve::serve(serve_cfg) => {
                res.map_err(anyhow::Error::from)
            }
            _ = shutdown_rx => {
                info!("shutdown signal received; stopping rustral server cleanly");
                Ok(())
            }
        }
    })
}
