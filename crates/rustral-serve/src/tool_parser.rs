//! Incremental parser for `<tool_call>...</tool_call>` and `<think>...</think>` blocks.
//!
//! Designed to eliminate upstream MiniMind issue #878 (streaming tool calls leaking into
//! `delta.content`): any potential tag prefix at the end of a chunk is held back until
//! disambiguated, and everything from `<tool_call>` through `</tool_call>` is buffered until
//! parsed into a structured [`ParsedToolCall`]. Malformed JSON inside a tag is logged as a
//! warning and emitted as plain content rather than silently dropped.

use serde_json::Value;
use uuid::Uuid;

const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

/// A completed, validated tool call extracted from `<tool_call>...</tool_call>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    /// Zero-based index of this call within the assistant response.
    pub index: usize,
    /// Unique identifier formatted as `call_<uuid>`.
    pub id: String,
    /// Function name extracted from the JSON `"name"` field.
    pub name: String,
    /// Function arguments serialized as a JSON string.
    pub arguments: String,
}

/// Incremental events emitted by [`ToolCallParser`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseEvent {
    /// Plain assistant text (never includes valid `<tool_call>` or `<think>` blocks).
    Content(String),
    /// Chain-of-thought text extracted from `<think>...</think>`.
    Reasoning(String),
    /// A structured function tool call parsed from `<tool_call>...</tool_call>`.
    ToolCall(ParsedToolCall),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    Normal { strip_leading_newlines: bool },
    InThinking { strip_leading_newlines: bool },
    InToolCall,
}

/// Incremental state machine that splits decoded text chunks into plain content,
/// `<think>` reasoning content, and structured `<tool_call>` events.
///
/// Both streaming SSE responses and non-streaming responses run through this exact parser
/// so both modes always produce identical parsed outputs.
#[derive(Debug, Clone)]
pub struct ToolCallParser {
    state: ParserState,
    pending: String,
    tool_index: usize,
}

impl Default for ToolCallParser {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolCallParser {
    /// Creates a new parser starting in normal content mode (`open_thinking = false`).
    pub fn new() -> Self {
        Self::with_open_thinking(false)
    }

    /// Creates a new parser. When `open_thinking` is `true`, the prompt already opened
    /// `<think>\n`, so incoming text is parsed as reasoning until `</think>` arrives.
    pub fn with_open_thinking(open_thinking: bool) -> Self {
        let state = if open_thinking {
            ParserState::InThinking {
                strip_leading_newlines: false,
            }
        } else {
            ParserState::Normal {
                strip_leading_newlines: false,
            }
        };
        Self {
            state,
            pending: String::new(),
            tool_index: 0,
        }
    }

    /// Feeds the next decoded text chunk and returns all events ready to emit immediately.
    pub fn push(&mut self, chunk: &str) -> Vec<ParseEvent> {
        if chunk.is_empty() {
            return Vec::new();
        }
        self.pending.push_str(chunk);
        let mut events = Vec::new();
        self.drain_ready(&mut events);
        events
    }

    /// Signals end-of-stream and flushes any held-back partial tags or unterminated blocks.
    pub fn finish(&mut self) -> Vec<ParseEvent> {
        let mut events = Vec::new();
        self.drain_ready(&mut events);

        let leftover = std::mem::take(&mut self.pending);
        match self.state {
            ParserState::Normal { .. } => {
                if !leftover.is_empty() {
                    events.push(ParseEvent::Content(leftover));
                }
            }
            ParserState::InThinking { .. } => {
                if !leftover.is_empty() {
                    events.push(ParseEvent::Reasoning(leftover));
                }
                self.state = ParserState::Normal {
                    strip_leading_newlines: false,
                };
            }
            ParserState::InToolCall => {
                tracing::warn!(
                    buffered_len = leftover.len(),
                    "unterminated <tool_call> tag at end of stream; flushing as plain content"
                );
                events.push(ParseEvent::Content(format!("{TOOL_OPEN}{leftover}")));
                self.state = ParserState::Normal {
                    strip_leading_newlines: false,
                };
            }
        }
        events
    }

    /// Returns the number of structured tool calls emitted so far.
    pub fn tool_call_count(&self) -> usize {
        self.tool_index
    }

    fn drain_ready(&mut self, events: &mut Vec<ParseEvent>) {
        loop {
            match self.state {
                ParserState::Normal {
                    ref mut strip_leading_newlines,
                } => {
                    if *strip_leading_newlines {
                        strip_prefix_newlines(&mut self.pending);
                        if self.pending.is_empty() {
                            break;
                        }
                        *strip_leading_newlines = false;
                    }

                    let next_tool = self.pending.find(TOOL_OPEN);
                    let next_think = self.pending.find(THINK_OPEN);

                    match earliest_tag(next_tool, next_think) {
                        Some((TagKind::Tool, pos)) => {
                            if pos > 0 {
                                events.push(ParseEvent::Content(self.pending[..pos].to_owned()));
                            }
                            self.pending.drain(..pos + TOOL_OPEN.len());
                            self.state = ParserState::InToolCall;
                        }
                        Some((TagKind::Think, pos)) => {
                            if pos > 0 {
                                events.push(ParseEvent::Content(self.pending[..pos].to_owned()));
                            }
                            self.pending.drain(..pos + THINK_OPEN.len());
                            self.state = ParserState::InThinking {
                                strip_leading_newlines: true,
                            };
                        }
                        None => {
                            let hold = longest_tag_prefix_suffix(&self.pending, TOOL_OPEN)
                                .max(longest_tag_prefix_suffix(&self.pending, THINK_OPEN));
                            let emit_len = self.pending.len() - hold;
                            if emit_len > 0 {
                                events
                                    .push(ParseEvent::Content(self.pending[..emit_len].to_owned()));
                                self.pending.drain(..emit_len);
                            }
                            break;
                        }
                    }
                }
                ParserState::InThinking {
                    ref mut strip_leading_newlines,
                } => {
                    if *strip_leading_newlines {
                        strip_prefix_newlines(&mut self.pending);
                        if self.pending.is_empty() {
                            break;
                        }
                        *strip_leading_newlines = false;
                    }

                    if let Some(pos) = self.pending.find(THINK_CLOSE) {
                        if pos > 0 {
                            events.push(ParseEvent::Reasoning(self.pending[..pos].to_owned()));
                        }
                        self.pending.drain(..pos + THINK_CLOSE.len());
                        self.state = ParserState::Normal {
                            strip_leading_newlines: true,
                        };
                    } else {
                        let hold = longest_tag_prefix_suffix(&self.pending, THINK_CLOSE);
                        let emit_len = self.pending.len() - hold;
                        if emit_len > 0 {
                            events.push(ParseEvent::Reasoning(self.pending[..emit_len].to_owned()));
                            self.pending.drain(..emit_len);
                        }
                        break;
                    }
                }
                ParserState::InToolCall => {
                    if let Some(pos) = self.pending.find(TOOL_CLOSE) {
                        let inner = self.pending[..pos].to_owned();
                        self.pending.drain(..pos + TOOL_CLOSE.len());
                        self.state = ParserState::Normal {
                            strip_leading_newlines: false,
                        };
                        match parse_tool_call_json(&inner) {
                            Ok((name, arguments)) => {
                                let index = self.tool_index;
                                self.tool_index += 1;
                                let id = format!("call_{}", Uuid::new_v4());
                                events.push(ParseEvent::ToolCall(ParsedToolCall {
                                    index,
                                    id,
                                    name,
                                    arguments,
                                }));
                            }
                            Err(reason) => {
                                tracing::warn!(
                                    reason = %reason,
                                    raw = %inner.trim(),
                                    "malformed JSON inside <tool_call>; falling back to plain content"
                                );
                                events.push(ParseEvent::Content(format!(
                                    "{TOOL_OPEN}{inner}{TOOL_CLOSE}"
                                )));
                            }
                        }
                    } else {
                        break;
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum TagKind {
    Tool,
    Think,
}

fn earliest_tag(tool: Option<usize>, think: Option<usize>) -> Option<(TagKind, usize)> {
    match (tool, think) {
        (Some(t), Some(h)) => {
            if t <= h {
                Some((TagKind::Tool, t))
            } else {
                Some((TagKind::Think, h))
            }
        }
        (Some(t), None) => Some((TagKind::Tool, t)),
        (None, Some(h)) => Some((TagKind::Think, h)),
        (None, None) => None,
    }
}

fn strip_prefix_newlines(buf: &mut String) {
    let trimmed_len = buf.bytes().take_while(|&b| b == b'\n').count();
    if trimmed_len > 0 {
        buf.drain(..trimmed_len);
    }
}

/// Returns the byte length of the longest suffix of `text` that is a strict non-empty
/// prefix of `tag`.
///
/// Works on raw bytes because every tag (`<tool_call>`, `<think>`, `</think>`) is pure ASCII,
/// so any matching suffix is guaranteed to start at a valid UTF-8 boundary.
pub(crate) fn longest_tag_prefix_suffix(text: &str, tag: &str) -> usize {
    let text_bytes = text.as_bytes();
    let tag_bytes = tag.as_bytes();
    let max_len = text_bytes.len().min(tag_bytes.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        let start = text_bytes.len() - len;
        if text_bytes[start..] == tag_bytes[..len] && text.is_char_boundary(start) {
            return len;
        }
    }
    0
}

fn parse_tool_call_json(raw: &str) -> std::result::Result<(String, String), String> {
    let trimmed = raw.trim();
    let value: Value =
        serde_json::from_str(trimmed).map_err(|err| format!("JSON parse error: {err}"))?;
    let obj = value
        .as_object()
        .ok_or_else(|| "tool call payload must be a JSON object".to_owned())?;
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "tool call JSON missing non-empty string field `name`".to_owned())?
        .to_owned();
    let arguments = match obj.get("arguments") {
        None => "{}".to_owned(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => serde_json::to_string(other)
            .map_err(|err| format!("failed to serialize tool arguments: {err}"))?,
    };
    Ok((name, arguments))
}
