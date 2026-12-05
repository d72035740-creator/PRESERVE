# PRESERVE Intelligence Platform — Launch & Disclosures

## 1. Launch Commands (Unified MCP Server)

```sh
# STDIO transport (default for Amber / Claude / Cursor / Antigravity MCP clients)
python -m preserve.mcp

# Streamable HTTP transport (remote/local HTTP profile)
python -m preserve.mcp --transport streamable-http --host 127.0.0.1 --port 8000

# SSE transport
python -m preserve.mcp --transport sse --host 127.0.0.1 --port 8000
```

## 2. Model Provider Configuration & Privacy Gate

- **Deterministic Mode (Default)**: With no provider env vars set, `ContextualService` runs deterministically with `model_calls = ()` and zero external data transmission.
- **Local Loopback Endpoint (Ollama / vLLM)**:
  ```sh
  export PRESERVE_MODEL_URL="http://127.0.0.1:11434/v1/chat/completions"
  export PRESERVE_MODEL="qwen2.5vl:7b"
  export PRESERVE_VISION=1
  ```
- **Google Gemini API (`GeminiProvider`)**:
  ```sh
  export GEMINI_API_KEY="<your-key>"
  export PRESERVE_GEMINI_MODEL="gemini-2.5-flash"
  export PRESERVE_VISION=1
  # Required explicit authorization before sending site photos/documents to non-loopback hosts:
  export PRESERVE_ALLOW_REMOTE_TRANSMISSION=1
  ```
- **Cost & Telemetry Disclosure**: Every model call records `ModelCall(provider, model, input_tokens, output_tokens, latency_s, estimated_cost_usd, failure, inference_returned)`. When `PRESERVE_INPUT_USD_PER_MILLION` / `PRESERVE_OUTPUT_USD_PER_MILLION` or usage counts are omitted, `estimated_cost_usd` is `None`.
- **Security & Privacy Controls**:
  - Remote non-loopback transmission is blocked by default unless `PRESERVE_ALLOW_REMOTE_TRANSMISSION=1`.
  - Uploaded text is scanned and quarantined for prompt-injection directives (`detect_prompt_injection`, `sanitize_untrusted_text`).
  - Artifact & image paths are strictly validated against traversal (`validate_safe_id`, `safe_resolve_within`, `PRESERVE_ALLOWED_IMAGE_ROOT`).
  - Concurrency is bounded (`asyncio.Semaphore(4)`), inputs are capped at `50 MB`, and external schedules are never mutated without human approval.
