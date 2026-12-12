//! SFT conversation parsing, chat pre/post-processing, and full-sequence label generation.

use std::path::Path;

use rand::Rng;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use rustral_tokenizer::Message;

use crate::error::{DataError, Result};
use crate::stats::IGNORE_INDEX;

/// Empty thinking block inserted by the chat template when no reasoning is present.
pub const EMPTY_THINK_TAG: &str = "<think>\n\n</think>\n\n";

/// Reference system prompts randomly prepended during SFT preprocessing.
pub const SYSTEM_PROMPTS: [&str; 10] = [
    "你是一个知识丰富的AI，尽力为用户提供准确的信息。",
    "你是minimind，一个小巧但有用的语言模型。",
    "你是一个专业的AI助手，请提供有价值的回答。",
    "你是minimind，请尽力帮助用户解决问题。",
    "你是一个可靠的AI，请给出准确的回答。",
    "You are a helpful AI assistant.",
    "You are minimind, a lightweight intelligent assistant.",
    "You are a friendly chatbot. Please answer the user's questions carefully.",
    "You are a knowledgeable AI. Try your best to provide accurate information.",
    "You are minimind, a small but useful language model.",
];

/// Raw conversation turn as stored in SFT JSONL files.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConversationTurn {
    /// Speaker role (`"system"`, `"user"`, `"assistant"`, or `"tool"`).
    pub role: String,
    /// Turn content text.
    #[serde(default)]
    pub content: Option<String>,
    /// Optional reasoning content.
    #[serde(default)]
    pub reasoning_content: Option<String>,
    /// Optional tool definitions (JSON string or parsed JSON array) on the system turn.
    #[serde(default)]
    pub tools: Option<Value>,
    /// Optional tool calls (JSON string or parsed JSON array) on an assistant turn.
    #[serde(default)]
    pub tool_calls: Option<Value>,
}

/// Prepends one of [`SYSTEM_PROMPTS`] with probability `add_system_ratio` unless
/// tool definitions are present or the conversation already starts with `system`.
pub fn pre_processing_chat(
    conversations: Vec<ConversationTurn>,
    add_system_ratio: f64,
    rng: &mut impl Rng,
) -> Vec<ConversationTurn> {
    if conversations.is_empty() || conversations.iter().any(has_tools) {
        return conversations;
    }
    if conversations[0].role != "system" && rng.random::<f64>() < add_system_ratio {
        let prompt = SYSTEM_PROMPTS[rng.random_range(0..SYSTEM_PROMPTS.len())];
        let mut out = Vec::with_capacity(conversations.len() + 1);
        out.push(ConversationTurn {
            role: "system".to_owned(),
            content: Some(prompt.to_owned()),
            reasoning_content: None,
            tools: None,
            tool_calls: None,
        });
        out.extend(conversations);
        return out;
    }
    conversations
}

/// Removes empty `<think>\n\n</think>\n\n` blocks with probability `1.0 - empty_think_ratio`
/// unless overridden by `remove_empty_think`.
pub fn post_processing_chat(
    prompt: &str,
    empty_think_ratio: f64,
    remove_empty_think: Option<bool>,
    rng: &mut impl Rng,
) -> String {
    if prompt.contains(EMPTY_THINK_TAG) {
        let should_remove =
            remove_empty_think.unwrap_or_else(|| rng.random::<f64>() > empty_think_ratio);
        if should_remove {
            return prompt.replace(EMPTY_THINK_TAG, "");
        }
    }
    prompt.to_owned()
}

/// Computes SFT supervision labels over the full, untruncated token sequence.
///
/// Every token strictly after `assistant_bos_ids` (`<|im_start|>assistant\n`)
/// up to and including the matching `assistant_eos_ids` (`<|im_end|>\n`)
/// receives its token ID as its label; all other positions receive [`IGNORE_INDEX`].
pub fn generate_labels(
    full_ids: &[u32],
    assistant_bos_ids: &[u32],
    assistant_eos_ids: &[u32],
) -> Vec<i64> {
    let mut labels = vec![IGNORE_INDEX; full_ids.len()];
    if assistant_bos_ids.is_empty() || assistant_eos_ids.is_empty() {
        return labels;
    }
    let mut i = 0;
    while i < full_ids.len() {
        if full_ids[i..].starts_with(assistant_bos_ids) {
            let start = i + assistant_bos_ids.len();
            let mut end = start;
            while end < full_ids.len() {
                if full_ids[end..].starts_with(assistant_eos_ids) {
                    break;
                }
                end += 1;
            }
            let span_end = (end + assistant_eos_ids.len()).min(full_ids.len());
            for j in start..span_end {
                labels[j] = i64::from(full_ids[j]);
            }
            i = if end < full_ids.len() {
                end + assistant_eos_ids.len()
            } else {
                full_ids.len()
            };
        } else {
            i += 1;
        }
    }
    labels
}

pub(crate) fn parse_conversations(
    value: &Value,
    path: &Path,
    line: usize,
) -> Result<Vec<ConversationTurn>> {
    let conv_val = value
        .get("conversations")
        .ok_or_else(|| DataError::MalformedRecord {
            path: path.to_path_buf(),
            line,
            message: "missing 'conversations' field".to_owned(),
        })?;
    serde_json::from_value(conv_val.clone()).map_err(|err| DataError::MalformedRecord {
        path: path.to_path_buf(),
        line,
        message: format!("invalid 'conversations' array: {err}"),
    })
}

pub(crate) fn convert_turns(
    turns: Vec<ConversationTurn>,
    path: &Path,
    line: usize,
) -> Result<(Vec<Message>, Option<Vec<Value>>)> {
    let mut messages = Vec::with_capacity(turns.len());
    let mut tools: Option<Vec<Value>> = None;

    for turn in turns {
        if turn.role == "system" {
            match turn.tools {
                None | Some(Value::Null) => {}
                Some(Value::String(s)) if s.is_empty() => {}
                Some(raw_tools) => {
                    tools = Some(parse_json_vec(raw_tools, "tools", path, line)?);
                }
            }
        }
        let tool_calls = match turn.tool_calls {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if s.is_empty() => None,
            Some(raw_calls) => Some(parse_json_vec(raw_calls, "tool_calls", path, line)?),
        };
        messages.push(Message {
            role: turn.role,
            content: turn.content.unwrap_or_default(),
            reasoning_content: turn.reasoning_content,
            tool_calls,
        });
    }

    Ok((messages, tools))
}

fn has_tools(turn: &ConversationTurn) -> bool {
    match &turn.tools {
        None | Some(Value::Null) => false,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(_) => true,
    }
}

fn parse_json_vec(raw: Value, field: &str, path: &Path, line: usize) -> Result<Vec<Value>> {
    let parsed = match raw {
        Value::String(s) => {
            serde_json::from_str::<Value>(&s).map_err(|err| DataError::MalformedRecord {
                path: path.to_path_buf(),
                line,
                message: format!("invalid JSON in '{field}' string: {err}"),
            })?
        }
        other => other,
    };
    match parsed {
        Value::Array(arr) => Ok(arr),
        _ => Err(DataError::MalformedRecord {
            path: path.to_path_buf(),
            line,
            message: format!("'{field}' must be a JSON array"),
        }),
    }
}
