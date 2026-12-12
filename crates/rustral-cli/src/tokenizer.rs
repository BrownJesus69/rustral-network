//! Tokenizer subcommands (`rustral tokenizer train|encode|decode`).

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::{Args, Subcommand};
use rustral_tokenizer::{train_bpe_with_options, TrainOptions};
use serde_json::json;

use crate::load_tokenizer;

#[derive(Debug, Subcommand)]
pub(crate) enum TokenizerSubcommand {
    /// Train a byte-level BPE tokenizer on one or more JSONL or plain-text files.
    Train(TokenizerTrainArgs),
    /// Encode a string into token IDs and display token pieces.
    Encode(TokenizerEncodeArgs),
    /// Decode space-separated token IDs back into text.
    Decode(TokenizerDecodeArgs),
}

#[derive(Debug, Args)]
pub(crate) struct TokenizerTrainArgs {
    /// Input corpus file(s) (`.jsonl` with `text` or `conversations`, or plain UTF-8 text).
    #[arg(long, required = true, num_args = 1..)]
    pub input: Vec<PathBuf>,
    /// Target vocabulary size (default `6400`).
    #[arg(long, default_value_t = 6400)]
    pub vocab_size: usize,
    /// Output directory where `tokenizer.json` and `tokenizer_config.json` are written.
    #[arg(long)]
    pub out: PathBuf,
    /// Total reserved special + additional + buffer tokens (default `36`, matching reference MiniMind).
    #[arg(long, default_value_t = 36)]
    pub total_added: usize,
}

#[derive(Debug, Args)]
pub(crate) struct TokenizerEncodeArgs {
    /// Text string to encode.
    pub text: String,
    /// Tokenizer directory or `tokenizer.json` path (auto-detects `./tokenizer` or `./fixtures` if omitted).
    #[arg(long, short = 't')]
    pub tokenizer: Option<PathBuf>,
    /// Include tokenizer special tokens during encoding.
    #[arg(long, default_value_t = false)]
    pub add_special_tokens: bool,
    /// Emit JSON output (`{"ids": [...], "tokens": [...], "count": N}`).
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub(crate) struct TokenizerDecodeArgs {
    /// Token IDs to decode.
    #[arg(required = true)]
    pub ids: Vec<u32>,
    /// Tokenizer directory or `tokenizer.json` path (auto-detects `./tokenizer` or `./fixtures` if omitted).
    #[arg(long, short = 't')]
    pub tokenizer: Option<PathBuf>,
    /// Skip special tokens when decoding.
    #[arg(long, default_value_t = false)]
    pub skip_special_tokens: bool,
}

pub(crate) fn dispatch_tokenizer(action: TokenizerSubcommand) -> Result<()> {
    match action {
        TokenizerSubcommand::Train(args) => run_train(args),
        TokenizerSubcommand::Encode(args) => run_encode(args),
        TokenizerSubcommand::Decode(args) => run_decode(args),
    }
}

fn run_train(args: TokenizerTrainArgs) -> Result<()> {
    if args.vocab_size == 0 {
        bail!("--vocab-size must be greater than 0");
    }
    let opts = TrainOptions::reference(args.vocab_size, args.total_added);
    let tok = train_bpe_with_options(&args.input, &opts, &args.out)
        .with_context(|| format!("failed to train tokenizer into {}", args.out.display()))?;

    println!(
        "trained tokenizer: vocab_size={} pad_id={} bos_id={} eos_id={} out={}",
        tok.vocab_size(),
        tok.pad_id(),
        tok.bos_id(),
        tok.eos_id(),
        args.out.display()
    );
    Ok(())
}

fn run_encode(args: TokenizerEncodeArgs) -> Result<()> {
    let tok_path = resolve_tokenizer_path(args.tokenizer.as_deref())?;
    let tok = load_tokenizer(&tok_path)?;
    let ids = tok
        .encode(&args.text, args.add_special_tokens)
        .context("failed to encode input text")?;
    let tokens: Vec<String> = ids
        .iter()
        .map(|&id| tok.id_to_token(id).unwrap_or_else(|| "<unk>".to_owned()))
        .collect();

    if args.json {
        let payload = json!({
            "count": ids.len(),
            "ids": ids,
            "tokens": tokens,
        });
        println!("{}", serde_json::to_string(&payload)?);
    } else {
        println!("count={}", ids.len());
        println!("ids={ids:?}");
        println!("tokens={tokens:?}");
    }
    Ok(())
}

fn run_decode(args: TokenizerDecodeArgs) -> Result<()> {
    let tok_path = resolve_tokenizer_path(args.tokenizer.as_deref())?;
    let tok = load_tokenizer(&tok_path)?;
    let text = tok
        .decode(&args.ids, args.skip_special_tokens)
        .context("failed to decode token IDs")?;
    println!("{text}");
    Ok(())
}

fn resolve_tokenizer_path(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        return Ok(p.to_path_buf());
    }
    for candidate in ["tokenizer.json", "tokenizer", "fixtures"] {
        let p = PathBuf::from(candidate);
        if p.exists() {
            return Ok(p);
        }
    }
    bail!(
        "no --tokenizer provided and none of ./tokenizer.json, ./tokenizer, or ./fixtures were found"
    )
}
