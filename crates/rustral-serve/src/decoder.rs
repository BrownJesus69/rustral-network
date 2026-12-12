//! Incremental UTF-8-safe BPE token decoding and stop-sequence filtering.

use rustral_tokenizer::RustralTokenizer;

use crate::error::Result;
use crate::tool_parser::longest_tag_prefix_suffix;

/// Incrementally decodes token IDs from a byte-level BPE tokenizer without emitting
/// spurious `U+FFFD` replacement characters when multi-byte UTF-8 characters span tokens.
#[derive(Debug)]
pub struct IncrementalDecoder<'a> {
    tokenizer: &'a RustralTokenizer,
    tokens: Vec<u32>,
    prev_index: usize,
    current_index: usize,
}

impl<'a> IncrementalDecoder<'a> {
    /// Creates a new incremental decoder backed by `tokenizer`.
    pub fn new(tokenizer: &'a RustralTokenizer) -> Self {
        Self {
            tokenizer,
            tokens: Vec::new(),
            prev_index: 0,
            current_index: 0,
        }
    }

    /// Pushes one newly generated token ID and returns any newly finalized UTF-8 text.
    pub fn push(&mut self, token_id: u32) -> Result<Option<String>> {
        self.tokens.push(token_id);
        let prev_text = if self.current_index > self.prev_index {
            self.tokenizer
                .decode(&self.tokens[self.prev_index..self.current_index], true)?
        } else {
            String::new()
        };
        let curr_text = self
            .tokenizer
            .decode(&self.tokens[self.prev_index..], true)?;

        if curr_text.len() <= prev_text.len() || curr_text.ends_with('\u{FFFD}') {
            return Ok(None);
        }

        let delta =
            if curr_text.is_char_boundary(prev_text.len()) && curr_text.starts_with(&prev_text) {
                curr_text[prev_text.len()..].to_owned()
            } else {
                let shared = common_char_prefix_bytes(&prev_text, &curr_text);
                curr_text[shared..].to_owned()
            };

        self.prev_index = self.current_index;
        self.current_index = self.tokens.len();

        if delta.is_empty() {
            Ok(None)
        } else {
            Ok(Some(delta))
        }
    }

    /// Flushes any trailing buffered tokens at end-of-stream.
    pub fn finish(&mut self) -> Result<Option<String>> {
        if self.current_index >= self.tokens.len() {
            return Ok(None);
        }
        let prev_text = if self.current_index > self.prev_index {
            self.tokenizer
                .decode(&self.tokens[self.prev_index..self.current_index], true)?
        } else {
            String::new()
        };
        let curr_text = self
            .tokenizer
            .decode(&self.tokens[self.prev_index..], true)?;
        self.prev_index = self.tokens.len();
        self.current_index = self.tokens.len();

        if curr_text.len() <= prev_text.len() {
            return Ok(None);
        }
        let delta =
            if curr_text.is_char_boundary(prev_text.len()) && curr_text.starts_with(&prev_text) {
                curr_text[prev_text.len()..].to_owned()
            } else {
                let shared = common_char_prefix_bytes(&prev_text, &curr_text);
                curr_text[shared..].to_owned()
            };
        if delta.is_empty() {
            Ok(None)
        } else {
            Ok(Some(delta))
        }
    }
}

fn common_char_prefix_bytes(a: &str, b: &str) -> usize {
    a.chars()
        .zip(b.chars())
        .take_while(|(ca, cb)| ca == cb)
        .map(|(ca, _)| ca.len_utf8())
        .sum()
}

/// Incremental stop-sequence detector that holds back potential partial matches at chunk
/// boundaries so stop sequences are never emitted into the output.
#[derive(Debug, Clone)]
pub struct StopFilter {
    sequences: Vec<String>,
    pending: String,
    triggered: bool,
}

impl StopFilter {
    /// Creates a new filter watching for any string in `sequences`.
    pub fn new(sequences: Vec<String>) -> Self {
        let sequences = sequences.into_iter().filter(|s| !s.is_empty()).collect();
        Self {
            sequences,
            pending: String::new(),
            triggered: false,
        }
    }

    /// Returns `true` if a stop sequence has already matched.
    pub fn is_triggered(&self) -> bool {
        self.triggered
    }

    /// Feeds decoded text and returns `(safe_prefix, matched_stop)`.
    pub fn push(&mut self, chunk: &str) -> (String, bool) {
        if self.triggered || chunk.is_empty() {
            return (String::new(), self.triggered);
        }
        if self.sequences.is_empty() {
            return (chunk.to_owned(), false);
        }

        self.pending.push_str(chunk);

        let earliest = self
            .sequences
            .iter()
            .filter_map(|seq| self.pending.find(seq.as_str()))
            .min();

        if let Some(pos) = earliest {
            let prefix = self.pending[..pos].to_owned();
            self.pending.clear();
            self.triggered = true;
            return (prefix, true);
        }

        let hold = self
            .sequences
            .iter()
            .map(|seq| longest_tag_prefix_suffix(&self.pending, seq))
            .max()
            .unwrap_or(0);
        let emit_len = self.pending.len() - hold;
        if emit_len > 0 {
            let safe = self.pending[..emit_len].to_owned();
            self.pending.drain(..emit_len);
            (safe, false)
        } else {
            (String::new(), false)
        }
    }

    /// Flushes any held-back suffix at end-of-stream when no stop sequence matched.
    pub fn finish(&mut self) -> String {
        if self.triggered {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}
