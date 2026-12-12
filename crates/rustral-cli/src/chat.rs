//! Interactive and one-shot terminal chat subcommand (`rustral chat`).

use std::fs;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use candle_core::DType;
use candle_nn::VarBuilder;
use clap::Args;
use rand::Rng;
use rustral_model::RustralModel;
use rustral_serve::decoder::IncrementalDecoder;
use rustral_serve::{GenerationParams, ModelTokenSource, TokenSource};
use rustral_tokenizer::{ChatOptions, Message, RustralTokenizer};
use rustral_train::{resolve_device, DeviceSpec, TrainDType};

use crate::{load_model_config, load_tokenizer};

/// Arguments for `rustral chat`.
#[derive(Debug, Args)]
pub(crate) struct ChatArgs {
    /// Model `.safetensors` weights file.
    #[arg(long)]
    pub weights: PathBuf,
    /// Model `config.json` (or training resume `state.json`). Auto-detected if omitted.
    #[arg(long)]
    pub config: Option<PathBuf>,
    /// Tokenizer directory or `tokenizer.json` file.
    #[arg(long)]
    pub tokenizer: PathBuf,
    /// Compute device (`auto`, `cpu`, `cuda:N`, `metal`).
    #[arg(long, default_value = "auto")]
    pub device: DeviceSpec,
    /// Optional system prompt prepended to conversations.
    #[arg(long)]
    pub system: Option<String>,
    /// Sampling temperature (`<= 0` selects greedy decoding, default `0.7`).
    #[arg(long, default_value_t = 0.7)]
    pub temperature: f64,
    /// Nucleus top-p cutoff in `(0.0, 1.0]` (default `0.9`).
    #[arg(long, default_value_t = 0.9)]
    pub top_p: f64,
    /// Top-k cutoff (`0` disables top-k, default `50`).
    #[arg(long, default_value_t = 50)]
    pub top_k: usize,
    /// Repetition penalty (`1.0` disables, default `1.0`).
    #[arg(long, default_value_t = 1.0)]
    pub repetition_penalty: f64,
    /// Maximum newly generated tokens per assistant turn (default `256`).
    #[arg(long, default_value_t = 256)]
    pub max_new_tokens: usize,
    /// Open `<think>` reasoning block in the chat template.
    #[arg(long, default_value_t = false)]
    pub open_thinking: bool,
    /// Number of prior user/assistant turns to retain in history (`0` disables history, default `10`).
    #[arg(long, default_value_t = 10)]
    pub history: usize,
    /// Optional deterministic RNG seed.
    #[arg(long)]
    pub seed: Option<u64>,
    /// One-shot non-interactive prompt (prints response to stdout and exits 0).
    #[arg(long)]
    pub prompt: Option<String>,
}

pub(crate) fn run_chat(args: ChatArgs) -> Result<()> {
    validate_sampling_args(&args)?;

    let resolved = resolve_device(args.device, TrainDType::F32)
        .with_context(|| format!("failed to resolve device '{}'", args.device))?;
    let model_cfg = load_model_config(args.config.as_deref(), &args.weights)?;
    let tokenizer = load_tokenizer(&args.tokenizer)?;

    let weight_bytes = fs::read(&args.weights)
        .with_context(|| format!("failed to read weights {}", args.weights.display()))?;
    let vb = VarBuilder::from_buffered_safetensors(weight_bytes, DType::F32, &resolved.device)
        .with_context(|| format!("failed to parse safetensors {}", args.weights.display()))?;
    let model = RustralModel::new(&model_cfg, vb)
        .with_context(|| format!("failed to build model from {}", args.weights.display()))?;
    let source = ModelTokenSource::new(model);

    if let Some(prompt_text) = args.prompt.as_deref() {
        let cancel = AtomicBool::new(false);
        let messages = build_messages(args.system.as_deref(), &[], prompt_text);
        let mut stdout = io::stdout().lock();
        let _ = generate_turn(&source, &tokenizer, &messages, &args, &cancel, &mut stdout)?;
        writeln!(stdout)?;
        stdout.flush()?;
        return Ok(());
    }

    run_interactive(&source, &tokenizer, &args)
}

fn run_interactive(
    source: &ModelTokenSource,
    tokenizer: &RustralTokenizer,
    args: &ChatArgs,
) -> Result<()> {
    let turn_cancel = Arc::new(AtomicBool::new(false));
    let signal_flag = Arc::clone(&turn_cancel);
    let _ = ctrlc::set_handler(move || {
        signal_flag.store(true, Ordering::SeqCst);
    });

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut stdout = io::stdout().lock();
    let mut history: Vec<Message> = Vec::new();
    let mut line = String::new();

    writeln!(stdout, "Rustral interactive chat (commands: /reset, /exit)")?;
    stdout.flush()?;

    loop {
        write!(stdout, "> ")?;
        stdout.flush()?;
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            writeln!(stdout)?;
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if input == "/exit" || input == "/quit" {
            break;
        }
        if input == "/reset" {
            history.clear();
            writeln!(stdout, "[history cleared]")?;
            stdout.flush()?;
            continue;
        }

        turn_cancel.store(false, Ordering::SeqCst);
        let messages = build_messages(args.system.as_deref(), &history, input);
        let reply = generate_turn(
            source,
            tokenizer,
            &messages,
            args,
            &turn_cancel,
            &mut stdout,
        )?;
        writeln!(stdout)?;
        stdout.flush()?;

        if args.history > 0 {
            history.push(Message::user(input));
            history.push(Message::assistant(reply));
            let max_msgs = args.history.saturating_mul(2);
            if history.len() > max_msgs {
                let excess = history.len() - max_msgs;
                history.drain(..excess);
            }
        }
    }
    Ok(())
}

fn build_messages(system: Option<&str>, history: &[Message], user_input: &str) -> Vec<Message> {
    let mut messages = Vec::with_capacity(history.len() + 2);
    if let Some(sys) = system {
        if !sys.is_empty() {
            messages.push(Message::system(sys));
        }
    }
    messages.extend(history.iter().cloned());
    messages.push(Message::user(user_input));
    messages
}

fn generate_turn<W: Write>(
    source: &ModelTokenSource,
    tokenizer: &RustralTokenizer,
    messages: &[Message],
    args: &ChatArgs,
    cancel: &AtomicBool,
    out: &mut W,
) -> Result<String> {
    let chat_opts = ChatOptions {
        tools: None,
        add_generation_prompt: true,
        open_thinking: args.open_thinking,
    };
    let rendered = tokenizer
        .apply_chat_template(messages, &chat_opts)
        .context("failed to render chat template")?;
    let prompt_tokens = tokenizer
        .encode(&rendered, false)
        .context("failed to tokenize chat prompt")?;

    let seed = args.seed.unwrap_or_else(|| rand::rng().random::<u64>());
    let params = GenerationParams {
        max_tokens: args.max_new_tokens,
        temperature: args.temperature,
        top_p: args.top_p,
        top_k: args.top_k,
        repetition_penalty: args.repetition_penalty,
        seed,
        eos_token_id: tokenizer.eos_id(),
    };

    let mut decoder = IncrementalDecoder::new(tokenizer);
    let mut reply = String::new();
    let mut stream_err: Option<anyhow::Error> = None;

    source
        .generate_tokens(&prompt_tokens, &params, cancel, &mut |tok| {
            match decoder.push(tok) {
                Ok(Some(chunk)) => {
                    if let Err(err) = out.write_all(chunk.as_bytes()).and_then(|()| out.flush()) {
                        stream_err = Some(err.into());
                        return false;
                    }
                    reply.push_str(&chunk);
                }
                Ok(None) => {}
                Err(err) => {
                    stream_err = Some(err.into());
                    return false;
                }
            }
            true
        })
        .context("text generation failed")?;

    if let Some(err) = stream_err {
        return Err(err);
    }

    if let Some(tail) = decoder.finish()? {
        out.write_all(tail.as_bytes())?;
        out.flush()?;
        reply.push_str(&tail);
    }

    Ok(reply)
}

fn validate_sampling_args(args: &ChatArgs) -> Result<()> {
    if !args.temperature.is_finite() {
        bail!("--temperature must be finite");
    }
    if !(args.top_p.is_finite() && args.top_p > 0.0 && args.top_p <= 1.0) {
        bail!("--top-p must be in (0.0, 1.0], got {}", args.top_p);
    }
    if !(args.repetition_penalty.is_finite() && args.repetition_penalty > 0.0) {
        bail!(
            "--repetition-penalty must be finite and positive, got {}",
            args.repetition_penalty
        );
    }
    Ok(())
}
