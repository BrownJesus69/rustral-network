//! Byte-level BPE tokenizer training matching the reference MiniMind setup.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

use serde_json::Value;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::{BpeTrainerBuilder, BPE};
use tokenizers::models::TrainerWrapper;
use tokenizers::pre_tokenizers::byte_level::ByteLevel as ByteLevelPreTokenizer;
use tokenizers::{AddedToken, Tokenizer};

use crate::config::{
    build_trained_config_json, DEFAULT_BOS_TOKEN, DEFAULT_EOS_TOKEN, DEFAULT_PAD_TOKEN,
    REFERENCE_ADDITIONAL_TOKENS, REFERENCE_SPECIAL_TOKENS,
};
use crate::error::{Result, TokenizerError};
use crate::tokenizer::RustralTokenizer;

/// Options for [`train_bpe_with_options`].
#[derive(Debug, Clone)]
pub struct TrainOptions {
    /// Target maximum vocabulary size.
    pub vocab_size: usize,
    /// Core special tokens placed first in the vocabulary (`special: true`).
    pub special_tokens: Vec<String>,
    /// Additional non-special added tokens placed immediately after `special_tokens`.
    pub additional_tokens: Vec<String>,
    /// Whether to embed [`crate::DEFAULT_CHAT_TEMPLATE`] in `tokenizer_config.json`.
    pub include_chat_template: bool,
    /// BOS token string recorded in `tokenizer_config.json`.
    pub bos_token: String,
    /// EOS token string recorded in `tokenizer_config.json`.
    pub eos_token: String,
    /// PAD token string recorded in `tokenizer_config.json`.
    pub pad_token: String,
}

impl TrainOptions {
    /// Creates training options with the reference MiniMind token layout
    /// (21 special tokens + 6 additional tokens + buffer tokens up to `total_added`).
    pub fn reference(vocab_size: usize, total_added: usize) -> Self {
        let special_tokens: Vec<String> = REFERENCE_SPECIAL_TOKENS
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        let mut additional_tokens: Vec<String> = REFERENCE_ADDITIONAL_TOKENS
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        let base_count = special_tokens.len() + additional_tokens.len();
        if total_added > base_count {
            for i in 1..=(total_added - base_count) {
                additional_tokens.push(format!("<|buffer{i}|>"));
            }
        }
        Self {
            vocab_size,
            special_tokens,
            additional_tokens,
            include_chat_template: true,
            bos_token: DEFAULT_BOS_TOKEN.to_owned(),
            eos_token: DEFAULT_EOS_TOKEN.to_owned(),
            pad_token: DEFAULT_PAD_TOKEN.to_owned(),
        }
    }
}

/// Trains a byte-level BPE tokenizer from `corpus_files` and writes
/// `tokenizer.json` and `tokenizer_config.json` into `out_dir`.
///
/// `special_tokens` are assigned the lowest token IDs in order, so passing
/// `["<|endoftext|>", "<|im_start|>", "<|im_end|>", ...]` gives them IDs
/// `0`, `1`, and `2` respectively.
///
/// Corpus files with a `.jsonl` extension are parsed line-by-line for either
/// `{"text": "..."}` or `{"conversations": [{"content": "..."}]}`; other files
/// are read as plain UTF-8 lines.
pub fn train_bpe<P: AsRef<Path>>(
    corpus_files: &[P],
    vocab_size: usize,
    special_tokens: &[String],
    out_dir: impl AsRef<Path>,
) -> Result<RustralTokenizer> {
    let options = TrainOptions {
        vocab_size,
        special_tokens: special_tokens.to_vec(),
        additional_tokens: Vec::new(),
        include_chat_template: true,
        bos_token: DEFAULT_BOS_TOKEN.to_owned(),
        eos_token: DEFAULT_EOS_TOKEN.to_owned(),
        pad_token: DEFAULT_PAD_TOKEN.to_owned(),
    };
    train_bpe_with_options(corpus_files, &options, out_dir)
}

/// Trains a byte-level BPE tokenizer using full [`TrainOptions`].
pub fn train_bpe_with_options<P: AsRef<Path>>(
    corpus_files: &[P],
    options: &TrainOptions,
    out_dir: impl AsRef<Path>,
) -> Result<RustralTokenizer> {
    if corpus_files.is_empty() {
        return Err(TokenizerError::InvalidConfig(
            "corpus_files must not be empty".to_owned(),
        ));
    }

    let texts = collect_corpus_texts(corpus_files)?;
    if texts.is_empty() {
        return Err(TokenizerError::EmptyCorpus);
    }

    let all_tokens: Vec<(String, bool)> = options
        .special_tokens
        .iter()
        .map(|t| (t.clone(), true))
        .chain(options.additional_tokens.iter().map(|t| (t.clone(), false)))
        .collect();

    let added_for_trainer: Vec<AddedToken> = all_tokens
        .iter()
        .map(|(tok, is_special)| AddedToken::from(tok.clone(), *is_special))
        .collect();

    let mut tokenizer = Tokenizer::new(BPE::default());
    tokenizer.with_pre_tokenizer(Some(ByteLevelPreTokenizer::new(false, true, true)));
    tokenizer.with_decoder(Some(ByteLevelDecoder::default()));

    let initial_alphabet: HashSet<char> = ByteLevelPreTokenizer::alphabet().into_iter().collect();
    let mut trainer: TrainerWrapper = BpeTrainerBuilder::new()
        .vocab_size(options.vocab_size)
        .show_progress(false)
        .initial_alphabet(initial_alphabet)
        .special_tokens(added_for_trainer)
        .build()
        .into();

    tokenizer
        .train(&mut trainer, texts.into_iter())
        .map_err(TokenizerError::backend)?;

    let out_dir = out_dir.as_ref();
    fs::create_dir_all(out_dir).map_err(|source| TokenizerError::Io {
        path: out_dir.to_path_buf(),
        source,
    })?;

    let tokenizer_json_path = out_dir.join("tokenizer.json");
    tokenizer
        .save(&tokenizer_json_path, true)
        .map_err(TokenizerError::backend)?;

    // Ensure `special` flags in tokenizer.json match `options.special_tokens`.
    let special_set: HashSet<&str> = options.special_tokens.iter().map(String::as_str).collect();
    fix_added_token_flags(&tokenizer_json_path, &special_set)?;

    // Build and write tokenizer_config.json.
    let mut added_with_ids = Vec::with_capacity(all_tokens.len());
    for (tok, is_special) in &all_tokens {
        if let Some(id) = tokenizer.token_to_id(tok) {
            added_with_ids.push((id, tok.clone(), *is_special));
        }
    }
    let config_json = build_trained_config_json(
        &added_with_ids,
        &options.bos_token,
        &options.eos_token,
        &options.pad_token,
        options.include_chat_template,
    );
    let config_path = out_dir.join("tokenizer_config.json");
    let serialized =
        serde_json::to_string_pretty(&config_json).map_err(|source| TokenizerError::Json {
            context: format!("serializing {}", config_path.display()),
            source,
        })?;
    fs::write(&config_path, serialized).map_err(|source| TokenizerError::Io {
        path: config_path,
        source,
    })?;

    RustralTokenizer::from_dir(out_dir)
}

fn collect_corpus_texts<P: AsRef<Path>>(corpus_files: &[P]) -> Result<Vec<String>> {
    let mut texts = Vec::new();
    for path_ref in corpus_files {
        let path = path_ref.as_ref();
        let file = File::open(path).map_err(|source| TokenizerError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let is_jsonl = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("jsonl"));

        let reader = BufReader::new(file);
        for (idx, line_res) in reader.lines().enumerate() {
            let line = line_res.map_err(|source| TokenizerError::Io {
                path: path.to_path_buf(),
                source,
            })?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if is_jsonl {
                let value: Value = serde_json::from_str(trimmed).map_err(|source| {
                    TokenizerError::MalformedCorpusLine {
                        path: path.to_path_buf(),
                        line: idx + 1,
                        source,
                    }
                })?;
                if let Some(extracted) = extract_jsonl_text(&value) {
                    if !extracted.trim().is_empty() {
                        texts.push(extracted);
                    }
                }
            } else {
                texts.push(line);
            }
        }
    }
    Ok(texts)
}

fn extract_jsonl_text(value: &Value) -> Option<String> {
    if let Some(text) = value.get("text") {
        return match text {
            Value::String(s) => Some(s.clone()),
            Value::Null => None,
            other => Some(other.to_string()),
        };
    }
    let convs = value.get("conversations")?.as_array()?;
    let parts: Vec<&str> = convs
        .iter()
        .filter_map(|item| item.get("content").and_then(Value::as_str))
        .filter(|s| !s.is_empty())
        .collect();
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n"))
    }
}

fn fix_added_token_flags(path: &Path, special_set: &HashSet<&str>) -> Result<()> {
    let raw = fs::read_to_string(path).map_err(|source| TokenizerError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut doc: Value = serde_json::from_str(&raw).map_err(|source| TokenizerError::Json {
        context: format!("parsing {}", path.display()),
        source,
    })?;
    if let Some(added) = doc.get_mut("added_tokens").and_then(Value::as_array_mut) {
        for entry in added {
            if let Some(content) = entry.get("content").and_then(Value::as_str) {
                let is_special = special_set.contains(content);
                if let Some(obj) = entry.as_object_mut() {
                    obj.insert("special".to_owned(), Value::Bool(is_special));
                }
            }
        }
    }
    let formatted = serde_json::to_string_pretty(&doc).map_err(|source| TokenizerError::Json {
        context: format!("serializing {}", path.display()),
        source,
    })?;
    fs::write(path, formatted).map_err(|source| TokenizerError::Io {
        path: path.to_path_buf(),
        source,
    })
}
