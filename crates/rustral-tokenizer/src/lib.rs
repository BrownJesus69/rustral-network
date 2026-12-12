//! Byte-level BPE tokenizer, chat template rendering, and BPE trainer for Rustral Network.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod chat;
pub mod config;
pub mod error;
pub mod tokenizer;
pub mod train;

pub use chat::{render_chat_template, to_python_json, ChatOptions, Message};
pub use config::{
    TokenizerConfig, DEFAULT_BOS_TOKEN, DEFAULT_CHAT_TEMPLATE, DEFAULT_EOS_TOKEN, DEFAULT_PAD_TOKEN,
};
pub use error::{Result, TokenizerError};
pub use tokenizer::RustralTokenizer;
pub use train::{train_bpe, train_bpe_with_options, TrainOptions};
