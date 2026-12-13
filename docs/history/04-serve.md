# Plan 04 - rustral-serve: OpenAI-compatible server with correct streaming tool calls

**Working directory:** the git worktree you were started in. Read `AGENTS.md` first. Plans 01 and 02 are merged: read the public APIs and READMEs of `rustral-model` (forward, `KvCache`, `generate`) and `rustral-tokenizer` (`RustralTokenizer`, `apply_chat_template`).
**Reference (read-only):** `D:\Coding\_refs\minimind\scripts\serve_openai_api.py`, `D:\Coding\_refs\minimind\eval_llm.py`. Re-implement in Rust.

## Goal
A library crate exposing `pub async fn serve(ServeConfig) -> Result<()>` (and `pub fn router(AppState) -> axum::Router` for tests) implementing an OpenAI-compatible API on top of rustral-model, with the upstream streaming tool-call bug (#878) designed out.

## Scope
Only `crates/rustral-serve/**` (Cargo.toml, src, tests). Do NOT edit other crates (the CLI wiring is done separately), root Cargo.toml, `plans/`, `fixtures/`, `AGENTS.md`. Dependencies in the crate Cargo.toml: `axum`, `tokio` (rt-multi-thread, macros, sync), `tokio-stream`, `futures`, `serde`, `serde_json`, `thiserror`, `tracing`, `uuid`, dev: `tower` (util), `http-body-util`, `tempfile`; path deps `rustral-model`, `rustral-tokenizer`.

## Required behaviour
- Endpoints: `GET /v1/models`, `GET /health`, `POST /v1/chat/completions` with fields `model, messages, tools, stream, max_tokens, temperature, top_p, top_k?, repetition_penalty?, seed?, stop?, open_thinking? (extension)`. Non-stream returns the OpenAI `chat.completion` object (`usage` with prompt/completion/total tokens, `finish_reason` `stop|length|tool_calls`). Stream returns SSE `chat.completion.chunk` events ending with `data: [DONE]`.
- Inference is blocking CPU/GPU work: run it on a dedicated worker thread (or `spawn_blocking`) fed by a bounded queue; the async handlers must never block the runtime. One model instance behind a mutex/worker; requests are served FIFO; a full queue returns HTTP 503 with an OpenAI-style error body. Client disconnect cancels generation (stop decoding promptly).
- **Tool-call parser (fixes upstream #878)** in `tool_parser.rs`: an incremental state machine fed decoded text chunks. Plain text is emitted immediately as `delta.content`; text from an opening `<tool_call>` tag through its closing `</tool_call>` is NEVER emitted as content. The tag may be split across chunk boundaries (e.g. `"<tool"`, `"_call>"`), including partial tag prefixes at the end of a chunk, which are held back until disambiguated. Complete calls are emitted as `delta.tool_calls` (`index`, `id` = `call_<uuid>`, `type: "function"`, `function.name`, `function.arguments` as a JSON string). Multiple calls in one response are supported. Malformed JSON inside a tag is returned as plain content with a logged warning (never dropped silently). At end of stream any held-back text is flushed as content. Non-stream mode must produce the identical parsed result.
- Chat prompt built with `RustralTokenizer::apply_chat_template` (tools, `open_thinking`); stop at eos id; `<think>...</think>` content is returned in `reasoning_content` (stream and non-stream) when present, and stripped from `content`.
- `ServeConfig{weights, config, tokenizer_dir, host, port, max_queue, default_max_tokens, device}`; loads the model from `.safetensors` + config json.
- No `unwrap/expect` outside tests; request validation errors return 400 with `{"error":{"message","type","code"}}`.

## Done when (run from repo root)
1. `cargo fmt --all -- --check`, `cargo clippy -p rustral-serve --all-targets -- -D warnings`, `cargo test -p rustral-serve` pass.
2. Tests (in-process via `tower::ServiceExt::oneshot`, using a tiny random-weight model built in the test and the `fixtures/tokenizer.json` tokenizer; the model output is irrelevant, so also inject a **scripted generator** trait object (`trait TokenSource`) so tests can feed exact token streams): (a) non-stream request returns valid JSON with usage, finish_reason; (b) stream request yields SSE lines ending in `[DONE]` and each chunk parses as JSON; (c) **tool-call parser**: feeding `Hello <tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>` split at EVERY possible byte boundary (property-style loop over all split points, also 3-way splits for a shorter sample) never emits `<tool_call>` or JSON text in content, and yields exactly one structured call with the right name and arguments; (d) two calls in one response; (e) malformed JSON in a tag falls back to content and logs; (f) held-back partial tag `"<tool"` followed by end-of-stream is flushed as content; (g) `<think>` splitting into `reasoning_content`; (h) queue-full returns 503; (i) bad request body returns 400 JSON error.
3. `crates/rustral-serve/README.md` with curl examples.

## Constraints
No `unsafe`, files < 400 lines, CPU only for tests.
