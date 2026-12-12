//! Core [`RustralTokenizer`] wrapper around Hugging Face `tokenizers`.

use std::path::Path;

use tokenizers::Tokenizer;

use crate::chat::{render_chat_template, ChatOptions, Message};
use crate::config::{
    TokenizerConfig, DEFAULT_BOS_TOKEN, DEFAULT_CHAT_TEMPLATE, DEFAULT_EOS_TOKEN, DEFAULT_PAD_TOKEN,
};
use crate::error::{Result, TokenizerError};

/// Byte-level BPE tokenizer with special-token metadata and chat template support.
#[derive(Debug, Clone)]
pub struct RustralTokenizer {
    inner: Tokenizer,
    bos_id: u32,
    eos_id: u32,
    pad_id: u32,
    bos_token: String,
    eos_token: String,
    pad_token: String,
    chat_template: String,
}

impl RustralTokenizer {
    /// Loads a tokenizer directly from a `tokenizer.json` file.
    ///
    /// Special tokens default to the reference MiniMind tokens
    /// (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`), and the chat template
    /// defaults to [`DEFAULT_CHAT_TEMPLATE`].
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let inner = Tokenizer::from_file(path).map_err(TokenizerError::backend)?;
        Self::from_parts(
            inner,
            DEFAULT_BOS_TOKEN.to_owned(),
            DEFAULT_EOS_TOKEN.to_owned(),
            DEFAULT_PAD_TOKEN.to_owned(),
            DEFAULT_CHAT_TEMPLATE.to_owned(),
        )
    }

    /// Loads a tokenizer from a directory containing `tokenizer.json` and
    /// `tokenizer_config.json`.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let tokenizer_path = dir.join("tokenizer.json");
        let config_path = dir.join("tokenizer_config.json");

        let inner = Tokenizer::from_file(&tokenizer_path).map_err(TokenizerError::backend)?;
        let config = TokenizerConfig::from_file(&config_path)?;
        let chat_template = config
            .chat_template
            .clone()
            .unwrap_or_else(|| DEFAULT_CHAT_TEMPLATE.to_owned());

        Self::from_parts(
            inner,
            config.bos_token_str().to_owned(),
            config.eos_token_str().to_owned(),
            config.pad_token_str().to_owned(),
            chat_template,
        )
    }

    pub(crate) fn from_parts(
        inner: Tokenizer,
        bos_token: String,
        eos_token: String,
        pad_token: String,
        chat_template: String,
    ) -> Result<Self> {
        let bos_id = resolve_special_id(&inner, "bos", &bos_token)?;
        let eos_id = resolve_special_id(&inner, "eos", &eos_token)?;
        let pad_id = resolve_special_id(&inner, "pad", &pad_token)?;
        Ok(Self {
            inner,
            bos_id,
            eos_id,
            pad_id,
            bos_token,
            eos_token,
            pad_token,
            chat_template,
        })
    }

    /// Encodes `text` into token IDs.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(TokenizerError::backend)?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Decodes token IDs back into a string.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        self.inner
            .decode(ids, skip_special)
            .map_err(TokenizerError::backend)
    }

    /// Renders a conversation into a prompt string using the configured chat template.
    pub fn apply_chat_template(
        &self,
        messages: &[Message],
        options: &ChatOptions,
    ) -> Result<String> {
        render_chat_template(&self.chat_template, messages, options)
    }

    /// Returns the BOS token ID.
    pub fn bos_id(&self) -> u32 {
        self.bos_id
    }

    /// Returns the EOS token ID.
    pub fn eos_id(&self) -> u32 {
        self.eos_id
    }

    /// Returns the PAD token ID.
    pub fn pad_id(&self) -> u32 {
        self.pad_id
    }

    /// Returns the total vocabulary size including added tokens.
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    /// Returns the BOS token string.
    pub fn bos_token(&self) -> &str {
        &self.bos_token
    }

    /// Returns the EOS token string.
    pub fn eos_token(&self) -> &str {
        &self.eos_token
    }

    /// Returns the PAD token string.
    pub fn pad_token(&self) -> &str {
        &self.pad_token
    }

    /// Looks up the token ID for a literal token string.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// Looks up the literal token string for a token ID.
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }

    /// Returns the active chat template string.
    pub fn chat_template(&self) -> &str {
        &self.chat_template
    }
}

fn resolve_special_id(inner: &Tokenizer, role: &'static str, token: &str) -> Result<u32> {
    inner
        .token_to_id(token)
        .ok_or_else(|| TokenizerError::MissingSpecialToken {
            role,
            token: token.to_owned(),
        })
}
