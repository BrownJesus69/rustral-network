# rustral-serve

OpenAI-compatible HTTP inference server for Rustral Network built on `axum`, `tokio`, `rustral-model`, and `rustral-tokenizer`.

## Features

- **Endpoints**:
  - `GET /health` — liveness probe and loaded model identifier.
  - `GET /v1/models` — OpenAI-compatible model list.
  - `POST /v1/chat/completions` — non-streaming (`chat.completion` with `usage` and `finish_reason`) and streaming SSE (`chat.completion.chunk` ending with `data: [DONE]`).
- **Dedicated FIFO inference worker**: blocking model forward passes run on a dedicated OS thread behind a bounded queue (`ServeConfig.max_queue`). Requests are served FIFO; a saturated queue immediately returns HTTP `503` with an OpenAI-style error JSON body. Client disconnect cancels generation promptly.
- **Incremental tool-call parser (fixes upstream #878)**: holds back partial `<tool_call>` tag prefixes across chunk boundaries so tool-call XML and JSON never leak into `delta.content`. Emits structured `delta.tool_calls` (`index`, `id: "call_<uuid>"`, `type: "function"`, `function.name`, `function.arguments`), supports multiple calls per turn, logs a warning and falls back to plain content on malformed JSON, and flushes held-back partial tags at end-of-stream. Stream and non-stream modes run the identical parser.
- **Reasoning extraction**: `<think>...</think>` blocks (including `open_thinking: true`) are extracted into `reasoning_content` and stripped from `content` in both streaming and non-streaming modes.

## Example `curl` requests

Health check:

```bash
curl -s http://127.0.0.1:8998/health
```

List loaded models:

```bash
curl -s http://127.0.0.1:8998/v1/models
```

Non-streaming chat completion:

```bash
curl -s http://127.0.0.1:8998/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "rustral",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "Hello!"}
    ],
    "stream": false,
    "max_tokens": 128,
    "temperature": 0.7,
    "top_p": 0.92
  }'
```

Streaming SSE chat completion with tools and `open_thinking`:

```bash
curl -N http://127.0.0.1:8998/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "rustral",
    "messages": [
      {"role": "user", "content": "What is the weather in Paris?"}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_weather",
          "description": "Get current weather for a city",
          "parameters": {
            "type": "object",
            "properties": {
              "city": {"type": "string"}
            },
            "required": ["city"]
          }
        }
      }
    ],
    "stream": true,
    "open_thinking": true,
    "max_tokens": 256,
    "temperature": 0.0
  }'
```

## Testing

```bash
cargo test -p rustral-serve
```
