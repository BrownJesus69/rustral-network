//! Server-Sent Events (SSE) stream adapter for `POST /v1/chat/completions`.

use std::convert::Infallible;
use std::pin::Pin;
use std::task::{Context, Poll};

use axum::response::sse::Event;
use futures::Stream;

use crate::api::{ChatCompletionChunk, ChunkChoice, ChunkDelta, DeltaToolCall, ToolCallFunction};
use crate::tool_parser::{ParseEvent, ParsedToolCall};
use crate::worker::{GenerationStream, WorkerEvent};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SseStage {
    SendRole,
    Streaming,
    SendDone,
    Finished,
}

/// Async SSE stream emitting OpenAI `chat.completion.chunk` events followed by `data: [DONE]`.
pub(crate) struct CompletionSseStream {
    stream: GenerationStream,
    id: String,
    created: u64,
    model: String,
    stage: SseStage,
}

impl CompletionSseStream {
    pub(crate) fn new(stream: GenerationStream, id: String, created: u64, model: String) -> Self {
        Self {
            stream,
            id,
            created,
            model,
            stage: SseStage::SendRole,
        }
    }

    fn make_chunk(&self, delta: ChunkDelta, finish_reason: Option<String>) -> Event {
        let chunk = ChatCompletionChunk {
            id: self.id.clone(),
            object: "chat.completion.chunk".to_owned(),
            created: self.created,
            model: self.model.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta,
                finish_reason,
            }],
        };
        match serde_json::to_string(&chunk) {
            Ok(json) => Event::default().data(json),
            Err(err) => {
                tracing::error!(error = %err, "failed to serialize SSE chunk");
                Event::default().data(format!("{{\"error\":\"{err}\"}}"))
            }
        }
    }
}

impl Stream for CompletionSseStream {
    type Item = std::result::Result<Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.as_mut().get_mut();
        match this.stage {
            SseStage::SendRole => {
                this.stage = SseStage::Streaming;
                let ev = this.make_chunk(
                    ChunkDelta {
                        role: Some("assistant".to_owned()),
                        ..ChunkDelta::default()
                    },
                    None,
                );
                Poll::Ready(Some(Ok(ev)))
            }
            SseStage::Streaming => match Pin::new(&mut this.stream.rx).poll_recv(cx) {
                Poll::Pending => Poll::Pending,
                Poll::Ready(Some(WorkerEvent::Parsed(parsed))) => {
                    let delta = match parsed {
                        ParseEvent::Content(text) => ChunkDelta {
                            content: Some(text),
                            ..ChunkDelta::default()
                        },
                        ParseEvent::Reasoning(text) => ChunkDelta {
                            reasoning_content: Some(text),
                            ..ChunkDelta::default()
                        },
                        ParseEvent::ToolCall(call) => ChunkDelta {
                            tool_calls: Some(vec![into_delta_tool_call(call)]),
                            ..ChunkDelta::default()
                        },
                    };
                    Poll::Ready(Some(Ok(this.make_chunk(delta, None))))
                }
                Poll::Ready(Some(WorkerEvent::Done { finish_reason, .. })) => {
                    this.stream.cancel_guard.mark_completed();
                    this.stage = SseStage::SendDone;
                    let ev = this.make_chunk(ChunkDelta::default(), Some(finish_reason.to_owned()));
                    Poll::Ready(Some(Ok(ev)))
                }
                Poll::Ready(Some(WorkerEvent::Error(msg))) => {
                    this.stream.cancel_guard.mark_completed();
                    this.stage = SseStage::SendDone;
                    tracing::error!(error = %msg, "streaming generation error");
                    let payload = serde_json::json!({
                        "error": {
                            "message": msg,
                            "type": "server_error",
                            "code": "internal_error"
                        }
                    });
                    Poll::Ready(Some(Ok(Event::default().data(payload.to_string()))))
                }
                Poll::Ready(None) => {
                    this.stream.cancel_guard.mark_completed();
                    this.stage = SseStage::Finished;
                    Poll::Ready(Some(Ok(Event::default().data("[DONE]"))))
                }
            },
            SseStage::SendDone => {
                this.stage = SseStage::Finished;
                Poll::Ready(Some(Ok(Event::default().data("[DONE]"))))
            }
            SseStage::Finished => Poll::Ready(None),
        }
    }
}

fn into_delta_tool_call(call: ParsedToolCall) -> DeltaToolCall {
    DeltaToolCall {
        index: call.index,
        id: call.id,
        call_type: "function".to_owned(),
        function: ToolCallFunction {
            name: call.name,
            arguments: call.arguments,
        },
    }
}
