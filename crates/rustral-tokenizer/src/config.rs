//! Configuration schema (`tokenizer_config.json`) and reference defaults.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::error::{Result, TokenizerError};

/// Default BOS token string matching the reference MiniMind tokenizer.
pub const DEFAULT_BOS_TOKEN: &str = "<|im_start|>";

/// Default EOS token string matching the reference MiniMind tokenizer.
pub const DEFAULT_EOS_TOKEN: &str = "<|im_end|>";

/// Default PAD/UNK token string matching the reference MiniMind tokenizer.
pub const DEFAULT_PAD_TOKEN: &str = "<|endoftext|>";

/// Default core special tokens in exact reference ID order (`0..21`).
pub const REFERENCE_SPECIAL_TOKENS: &[&str] = &[
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_pad|>",
    "<tts_pad>",
    "<tts_text_bos>",
    "<tts_text_eod>",
    "<tts_text_bos_single>",
];

/// Default non-special added tokens in reference ID order (`21..27`).
pub const REFERENCE_ADDITIONAL_TOKENS: &[&str] = &[
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
];

/// Reference Jinja chat template verbatim from `tokenizer_config.json`.
pub const DEFAULT_CHAT_TEMPLATE: &str = "{%- if tools %}\n    {{- '<|im_start|>system\\n' }}\n    {%- if messages[0].role == 'system' %}\n        {{- messages[0].content + '\\n\\n' }}\n    {%- endif %}\n    {{- \"# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>\" }}\n    {%- for tool in tools %}\n        {{- \"\\n\" }}\n        {{- tool | tojson }}\n    {%- endfor %}\n    {{- \"\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\\"name\\\": <function-name>, \\\"arguments\\\": <args-json-object>}\\n</tool_call><|im_end|>\\n\" }}\n{%- else %}\n    {%- if messages[0].role == 'system' %}\n        {{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}\n    {%- endif %}\n{%- endif %}\n{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}\n{%- for message in messages[::-1] %}\n    {%- set index = (messages|length - 1) - loop.index0 %}\n    {%- if ns.multi_step_tool and message.role == \"user\" and message.content is string and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}\n        {%- set ns.multi_step_tool = false %}\n        {%- set ns.last_query_index = index %}\n    {%- endif %}\n{%- endfor %}\n{%- for message in messages %}\n    {%- if message.content is string %}\n        {%- set content = message.content %}\n    {%- else %}\n        {%- set content = '' %}\n    {%- endif %}\n    {%- if (message.role == \"user\") or (message.role == \"system\" and not loop.first) %}\n        {{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n' }}\n    {%- elif message.role == \"assistant\" %}\n        {%- set reasoning_content = '' %}\n        {%- if message.reasoning_content is string %}\n            {%- set reasoning_content = message.reasoning_content %}\n        {%- else %}\n            {%- if '</think>' in content %}\n                {%- set reasoning_content = content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}\n                {%- set content = content.split('</think>')[-1].lstrip('\\n') %}\n            {%- endif %}\n        {%- endif %}\n        {%- if true %}\n            {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content.strip('\\n') + '\\n</think>\\n\\n' + content.lstrip('\\n') }}\n        {%- endif %}\n        {%- if message.tool_calls %}\n            {%- for tool_call in message.tool_calls %}\n                {%- if (loop.first and content) or (not loop.first) %}\n                    {{- '\\n' }}\n                {%- endif %}\n                {%- if tool_call.function %}\n                    {%- set tool_call = tool_call.function %}\n                {%- endif %}\n                {{- '<tool_call>\\n{\"name\": \"' }}\n                {{- tool_call.name }}\n                {{- '\", \"arguments\": ' }}\n                {%- if tool_call.arguments is string %}\n                    {{- tool_call.arguments }}\n                {%- else %}\n                    {{- tool_call.arguments | tojson }}\n                {%- endif %}\n                {{- '}\\n</tool_call>' }}\n            {%- endfor %}\n        {%- endif %}\n        {{- '<|im_end|>\\n' }}\n    {%- elif message.role == \"tool\" %}\n        {%- if loop.first or (messages[loop.index0 - 1].role != \"tool\") %}\n            {{- '<|im_start|>user' }}\n        {%- endif %}\n        {{- '\\n<tool_response>\\n' }}\n        {{- content }}\n        {{- '\\n</tool_response>' }}\n        {%- if loop.last or (messages[loop.index0 + 1].role != \"tool\") %}\n            {{- '<|im_end|>\\n' }}\n        {%- endif %}\n    {%- endif %}\n{%- endfor %}\n{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n    {%- if open_thinking is defined and open_thinking is true %}\n        {{- '<think>\\n' }}\n    {%- else %}\n        {{- '<think>\\n\\n</think>\\n\\n' }}\n    {%- endif %}\n{%- endif %}";

/// Subset of fields from Hugging Face `tokenizer_config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizerConfig {
    /// Beginning-of-sequence token string.
    #[serde(default)]
    pub bos_token: Option<TokenField>,
    /// End-of-sequence token string.
    #[serde(default)]
    pub eos_token: Option<TokenField>,
    /// Padding token string.
    #[serde(default)]
    pub pad_token: Option<TokenField>,
    /// Unknown token string.
    #[serde(default)]
    pub unk_token: Option<TokenField>,
    /// Optional Jinja2 chat template string.
    #[serde(default)]
    pub chat_template: Option<String>,
    /// Optional maximum sequence length recorded by the tokenizer.
    #[serde(default)]
    pub model_max_length: Option<usize>,
}

/// Token field in `tokenizer_config.json`, which may be either a plain string
/// or a Hugging Face AddedToken object (`{"content": "..."}`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TokenField {
    /// Plain token string.
    Plain(String),
    /// Structured AddedToken entry.
    Detailed {
        /// Literal token string.
        content: String,
    },
}

impl TokenField {
    /// Returns the literal token string.
    pub fn as_str(&self) -> &str {
        match self {
            Self::Plain(s) => s.as_str(),
            Self::Detailed { content } => content.as_str(),
        }
    }
}

impl TokenizerConfig {
    /// Reads and parses a `tokenizer_config.json` file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let raw = fs::read_to_string(path).map_err(|source| TokenizerError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        serde_json::from_str(&raw).map_err(|source| TokenizerError::Json {
            context: format!("parsing {}", path.display()),
            source,
        })
    }

    /// Returns the configured BOS token string or the reference default.
    pub fn bos_token_str(&self) -> &str {
        self.bos_token
            .as_ref()
            .map(TokenField::as_str)
            .unwrap_or(DEFAULT_BOS_TOKEN)
    }

    /// Returns the configured EOS token string or the reference default.
    pub fn eos_token_str(&self) -> &str {
        self.eos_token
            .as_ref()
            .map(TokenField::as_str)
            .unwrap_or(DEFAULT_EOS_TOKEN)
    }

    /// Returns the configured PAD token string, falling back to `unk_token` or default.
    pub fn pad_token_str(&self) -> &str {
        self.pad_token
            .as_ref()
            .or(self.unk_token.as_ref())
            .map(TokenField::as_str)
            .unwrap_or(DEFAULT_PAD_TOKEN)
    }
}

/// Builds a `tokenizer_config.json` document for a freshly trained tokenizer.
pub(crate) fn build_trained_config_json(
    added_tokens: &[(u32, String, bool)],
    bos_token: &str,
    eos_token: &str,
    pad_token: &str,
    include_chat_template: bool,
) -> Value {
    let mut decoder_map = Map::new();
    let mut additional_special = Vec::new();
    for (id, content, is_special) in added_tokens {
        decoder_map.insert(
            id.to_string(),
            json!({
                "content": content,
                "lstrip": false,
                "normalized": false,
                "rstrip": false,
                "single_word": false,
                "special": is_special,
            }),
        );
        if *is_special && content != pad_token {
            additional_special.push(Value::String(content.clone()));
        }
    }

    let mut root = Map::new();
    root.insert("add_bos_token".into(), Value::Bool(false));
    root.insert("add_eos_token".into(), Value::Bool(false));
    root.insert("add_prefix_space".into(), Value::Bool(false));
    root.insert("added_tokens_decoder".into(), Value::Object(decoder_map));
    root.insert(
        "additional_special_tokens".into(),
        Value::Array(additional_special),
    );
    root.insert("bos_token".into(), Value::String(bos_token.to_owned()));
    root.insert("clean_up_tokenization_spaces".into(), Value::Bool(false));
    root.insert("eos_token".into(), Value::String(eos_token.to_owned()));
    root.insert("legacy".into(), Value::Bool(true));
    root.insert("model_max_length".into(), json!(131072));
    root.insert("pad_token".into(), Value::String(pad_token.to_owned()));
    root.insert("sp_model_kwargs".into(), json!({}));
    root.insert("spaces_between_special_tokens".into(), Value::Bool(false));
    root.insert("unk_token".into(), Value::String(pad_token.to_owned()));
    if include_chat_template {
        root.insert(
            "chat_template".into(),
            Value::String(DEFAULT_CHAT_TEMPLATE.to_owned()),
        );
    }
    root.insert(
        "tokenizer_class".into(),
        Value::String("PreTrainedTokenizerFast".to_owned()),
    );
    Value::Object(root)
}
