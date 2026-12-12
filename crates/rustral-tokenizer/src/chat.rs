//! Chat message types and chat template rendering.

use std::io;

use minijinja::{Environment, Value as JinjaValue};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::ser::{CompactFormatter, Formatter};
use serde_json::{Serializer, Value};

use crate::config::DEFAULT_CHAT_TEMPLATE;
use crate::error::{Result, TokenizerError};

/// A single turn in a chat conversation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    /// Speaker role (`"system"`, `"user"`, `"assistant"`, or `"tool"`).
    pub role: String,
    /// Message text content (defaults to empty string when omitted or `null`).
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub content: String,
    /// Optional chain-of-thought reasoning for an assistant turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Optional tool calls invoked in an assistant turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<Value>>,
}

impl Message {
    /// Creates a `system` message.
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_owned(),
            content: content.into(),
            reasoning_content: None,
            tool_calls: None,
        }
    }

    /// Creates a `user` message.
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_owned(),
            content: content.into(),
            reasoning_content: None,
            tool_calls: None,
        }
    }

    /// Creates an `assistant` message with no separate reasoning or tool calls.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_owned(),
            content: content.into(),
            reasoning_content: None,
            tool_calls: None,
        }
    }

    /// Creates a `tool` response message.
    pub fn tool(content: impl Into<String>) -> Self {
        Self {
            role: "tool".to_owned(),
            content: content.into(),
            reasoning_content: None,
            tool_calls: None,
        }
    }
}

/// Options controlling [`crate::RustralTokenizer::apply_chat_template`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ChatOptions {
    /// Optional tool definitions to inject into the system prompt block.
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    /// Append the assistant turn header (`<|im_start|>assistant\n...`) at the end.
    #[serde(default)]
    pub add_generation_prompt: bool,
    /// When `add_generation_prompt` is true, leave `<think>\n` open instead of closed.
    #[serde(default)]
    pub open_thinking: bool,
}

fn deserialize_null_default<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<String>::deserialize(deserializer)?.unwrap_or_default())
}

/// `serde_json` formatter matching Python `json.dumps(..., ensure_ascii=False)`
/// default separators (`", "` and `": "`).
struct PythonJsonFormatter(CompactFormatter);

impl Formatter for PythonJsonFormatter {
    fn begin_array_value<W>(&mut self, writer: &mut W, first: bool) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W>(&mut self, writer: &mut W, first: bool) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_value<W>(&mut self, writer: &mut W) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        writer.write_all(b": ")
    }
}

/// Serializes a JSON value with Python `json.dumps` default formatting
/// (`separators=(", ", ": ")`, `ensure_ascii=False`, preserving key order).
pub fn to_python_json(value: &Value) -> Result<String> {
    let mut buf = Vec::new();
    let mut ser = Serializer::with_formatter(&mut buf, PythonJsonFormatter(CompactFormatter));
    value
        .serialize(&mut ser)
        .map_err(|source| TokenizerError::Json {
            context: "serializing tojson value".to_owned(),
            source,
        })?;
    String::from_utf8(buf)
        .map_err(|err| TokenizerError::Template(format!("non-UTF8 JSON output: {err}")))
}

/// Renders a chat template against `messages` and `options`.
///
/// Uses an exact native implementation for the reference MiniMind template
/// (which uses Jinja2 `namespace` attribute mutation and negative-step slicing)
/// and falls back to `minijinja` with Python compatibility and `tojson` for
/// custom templates.
pub fn render_chat_template(
    template: &str,
    messages: &[Message],
    options: &ChatOptions,
) -> Result<String> {
    if template == DEFAULT_CHAT_TEMPLATE {
        return render_reference_template(messages, options);
    }
    render_with_minijinja(template, messages, options)
}

fn is_json_truthy(val: &Value) -> bool {
    match val {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(m) => !m.is_empty(),
    }
}

/// Byte-for-byte Rust implementation of [`DEFAULT_CHAT_TEMPLATE`].
pub fn render_reference_template(messages: &[Message], options: &ChatOptions) -> Result<String> {
    let mut out = String::new();
    let tools = options.tools.as_deref().filter(|t| !t.is_empty());

    // System header and optional tools block.
    if let Some(tools_slice) = tools {
        out.push_str("<|im_start|>system\n");
        if let Some(first) = messages.first() {
            if first.role == "system" {
                out.push_str(&first.content);
                out.push_str("\n\n");
            }
        }
        out.push_str(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n<tools>",
        );
        for tool in tools_slice {
            out.push('\n');
            out.push_str(&to_python_json(tool)?);
        }
        out.push_str(
            "\n</tools>\n\nFor each function call, return a json object with function name and \
             arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n\
             {\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n",
        );
    } else if let Some(first) = messages.first() {
        if first.role == "system" {
            out.push_str("<|im_start|>system\n");
            out.push_str(&first.content);
            out.push_str("<|im_end|>\n");
        }
    }

    // Message turns.
    for (idx, message) in messages.iter().enumerate() {
        let mut content = message.content.as_str();
        if message.role == "user" || (message.role == "system" && idx > 0) {
            out.push_str("<|im_start|>");
            out.push_str(&message.role);
            out.push('\n');
            out.push_str(content);
            out.push_str("<|im_end|>\n");
        } else if message.role == "assistant" {
            let reasoning: &str = if let Some(rc) = message.reasoning_content.as_deref() {
                rc
            } else if content.contains("</think>") {
                let before_close = content.split("</think>").next().unwrap_or("");
                let r = before_close
                    .trim_end_matches('\n')
                    .rsplit("<think>")
                    .next()
                    .unwrap_or("")
                    .trim_start_matches('\n');
                content = content
                    .rsplit("</think>")
                    .next()
                    .unwrap_or("")
                    .trim_start_matches('\n');
                r
            } else {
                ""
            };

            out.push_str("<|im_start|>");
            out.push_str(&message.role);
            out.push_str("\n<think>\n");
            out.push_str(reasoning.trim_matches('\n'));
            out.push_str("\n</think>\n\n");
            out.push_str(content.trim_start_matches('\n'));

            if let Some(tool_calls) = message.tool_calls.as_deref() {
                for (tc_idx, raw_call) in tool_calls.iter().enumerate() {
                    if (tc_idx == 0 && !content.is_empty()) || tc_idx > 0 {
                        out.push('\n');
                    }
                    let tc = raw_call
                        .get("function")
                        .filter(|v| is_json_truthy(v))
                        .unwrap_or(raw_call);
                    let name = tc.get("name").and_then(Value::as_str).unwrap_or("");
                    out.push_str("<tool_call>\n{\"name\": \"");
                    out.push_str(name);
                    out.push_str("\", \"arguments\": ");
                    match tc.get("arguments") {
                        Some(Value::String(s)) => out.push_str(s),
                        Some(other) => out.push_str(&to_python_json(other)?),
                        None => out.push_str("null"),
                    }
                    out.push_str("}\n</tool_call>");
                }
            }
            out.push_str("<|im_end|>\n");
        } else if message.role == "tool" {
            let prev_is_tool = idx > 0 && messages[idx - 1].role == "tool";
            if !prev_is_tool {
                out.push_str("<|im_start|>user");
            }
            out.push_str("\n<tool_response>\n");
            out.push_str(content);
            out.push_str("\n</tool_response>");
            let next_is_tool = idx + 1 < messages.len() && messages[idx + 1].role == "tool";
            if !next_is_tool {
                out.push_str("<|im_end|>\n");
            }
        }
    }

    // Optional generation prompt.
    if options.add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
        if options.open_thinking {
            out.push_str("<think>\n");
        } else {
            out.push_str("<think>\n\n</think>\n\n");
        }
    }

    Ok(out)
}

fn render_with_minijinja(
    template: &str,
    messages: &[Message],
    options: &ChatOptions,
) -> Result<String> {
    let mut env = Environment::new();
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_filter(
        "tojson",
        |val: JinjaValue| -> std::result::Result<String, minijinja::Error> {
            let json_val = serde_json::to_value(&val).map_err(|err| {
                minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, err.to_string())
            })?;
            to_python_json(&json_val).map_err(|err| {
                minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, err.to_string())
            })
        },
    );
    env.add_template("chat", template)
        .map_err(|err| TokenizerError::Template(err.to_string()))?;
    let tmpl = env
        .get_template("chat")
        .map_err(|err| TokenizerError::Template(err.to_string()))?;

    let ctx = minijinja::context! {
        messages => messages,
        tools => options.tools,
        add_generation_prompt => options.add_generation_prompt,
        open_thinking => options.open_thinking,
    };
    tmpl.render(ctx)
        .map_err(|err| TokenizerError::Template(err.to_string()))
}
