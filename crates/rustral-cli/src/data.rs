//! Dataset inspection and validation subcommands (`rustral data stats`).

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{Args, Subcommand, ValueEnum};
use rustral_data::{DataError, DatasetStats, PretrainDataset, SftConfig, SftDataset, IGNORE_INDEX};

use crate::load_tokenizer;

#[derive(Debug, Subcommand)]
pub(crate) enum DataSubcommand {
    /// Scan a JSONL dataset and report sample, token, truncation, supervision, and malformed-line statistics.
    Stats(DataStatsArgs),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum DataMode {
    /// Pretraining format: `{"text": "..."}`.
    Pretrain,
    /// Supervised fine-tuning format: `{"conversations": [{"role": "...", "content": "..."}]}`.
    Sft,
}

impl DataMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Pretrain => "pretrain",
            Self::Sft => "sft",
        }
    }
}

#[derive(Debug, Args)]
pub(crate) struct DataStatsArgs {
    /// Input JSONL dataset file.
    #[arg(long)]
    pub file: PathBuf,
    /// Tokenizer directory or `tokenizer.json` file.
    #[arg(long)]
    pub tokenizer: PathBuf,
    /// Dataset format mode (`pretrain` or `sft`).
    #[arg(long, value_enum)]
    pub mode: DataMode,
    /// Maximum sequence length used to evaluate truncation and SFT supervision loss (default `512`).
    #[arg(long, default_value_t = 512)]
    pub max_seq_len: usize,
    /// Deterministic RNG seed for SFT preprocessing (default `42`).
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Optional override for SFT random system-prompt insertion probability (defaults to `SftConfig` default `0.2`).
    #[arg(long)]
    pub add_system_ratio: Option<f64>,
}

pub(crate) fn dispatch_data(action: DataSubcommand) -> Result<()> {
    match action {
        DataSubcommand::Stats(args) => run_stats(args),
    }
}

fn run_stats(args: DataStatsArgs) -> Result<()> {
    let tokenizer = load_tokenizer(&args.tokenizer)?;
    let pad_i64 = i64::from(tokenizer.pad_id());

    let mut total_tokens: usize = 0;
    let mut supervised_tokens: usize = 0;
    let mut malformed_lines: Vec<(usize, String)> = Vec::new();

    let stats: DatasetStats = match args.mode {
        DataMode::Pretrain => {
            let ds = PretrainDataset::new(&args.file, Arc::clone(&tokenizer), args.max_seq_len)
                .with_context(|| {
                    format!("failed to open pretrain dataset {}", args.file.display())
                })?;
            for idx in 0..ds.len() {
                match ds.get(idx) {
                    Ok(sample) => {
                        total_tokens +=
                            sample.input_ids.iter().filter(|&&id| id != pad_i64).count();
                        supervised_tokens +=
                            sample.labels.iter().filter(|&&l| l != IGNORE_INDEX).count();
                    }
                    Err(err) => record_malformed_line(&mut malformed_lines, idx + 1, err),
                }
            }
            ds.stats()?
        }
        DataMode::Sft => {
            let mut cfg = SftConfig::new(args.max_seq_len);
            cfg.seed = args.seed;
            if let Some(ratio) = args.add_system_ratio {
                cfg.add_system_ratio = ratio;
            }
            let ds = SftDataset::new(&args.file, Arc::clone(&tokenizer), cfg)
                .with_context(|| format!("failed to open SFT dataset {}", args.file.display()))?;
            for idx in 0..ds.len() {
                match ds.get(idx) {
                    Ok(Some(sample)) => {
                        total_tokens +=
                            sample.input_ids.iter().filter(|&&id| id != pad_i64).count();
                        supervised_tokens +=
                            sample.labels.iter().filter(|&&l| l != IGNORE_INDEX).count();
                    }
                    Ok(None) => {}
                    Err(err) => record_malformed_line(&mut malformed_lines, idx + 1, err),
                }
            }
            ds.stats()?
        }
    };

    println!("file={}", args.file.display());
    println!("mode={}", args.mode.as_str());
    println!("max_seq_len={}", args.max_seq_len);
    println!(
        "samples={} emitted={} total_tokens={} supervised_tokens={}",
        stats.total_seen, stats.emitted, total_tokens, supervised_tokens
    );
    println!(
        "truncated={} dropped_no_supervision={} malformed={}",
        stats.truncated, stats.dropped_no_supervision, stats.malformed
    );

    if !malformed_lines.is_empty() {
        let line_nums: Vec<String> = malformed_lines.iter().map(|(l, _)| l.to_string()).collect();
        println!("malformed_lines=[{}]", line_nums.join(", "));
        for (line, msg) in malformed_lines.iter().take(10) {
            println!("  line {line}: {msg}");
        }
        if malformed_lines.len() > 10 {
            println!(
                "  ... and {} more malformed lines",
                malformed_lines.len() - 10
            );
        }
        match args.mode {
            DataMode::Pretrain => {
                println!(r#"expected_format={{"text": "<document text>"}}"#);
            }
            DataMode::Sft => {
                println!(
                    r#"expected_format={{"conversations": [{{"role": "user", "content": "..."}}, {{"role": "assistant", "content": "..."}}]}}"#
                );
            }
        }
    }

    if stats.dropped_no_supervision > 0 {
        println!(
            "note: {} SFT sample(s) had no assistant tokens within max_seq_len={} and will be dropped during training rather than producing all-ignored (-100) labels",
            stats.dropped_no_supervision, args.max_seq_len
        );
    }

    Ok(())
}

fn record_malformed_line(out: &mut Vec<(usize, String)>, fallback_line: usize, err: DataError) {
    let line = match &err {
        DataError::MalformedJsonLine { line, .. }
        | DataError::InvalidUtf8Line { line, .. }
        | DataError::MalformedRecord { line, .. } => *line,
        _ => fallback_line,
    };
    out.push((line, err.to_string()));
}
