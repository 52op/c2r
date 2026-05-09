# c2r

Use [OpenAI Codex](https://github.com/openai/codex) with Zhipu GLM or any OpenAI-compatible Chat Completions API.

c2r is a lightweight proxy that converts Codex's `/responses` requests to `/chat/completions` format in real-time, supporting both streaming (SSE) and non-streaming modes.

## Two Scripts

| Script | Purpose | Target |
|--------|---------|--------|
| `glm2r.py` | Zhipu-specific | Zhipu GLM API |
| `c2r.py` | Generic | OpenAI, DeepSeek, Moonshot, Ollama, vLLM, etc. |

## Features

- Bidirectional conversion: Responses API ↔ Chat Completions
- Streaming (SSE) and non-streaming support
- Full function call / tool use conversion
- Connection pooling to reduce TLS handshake overhead
- Concurrency control to avoid upstream rate limits
- Automatic retry on 429/5xx with random jitter
- Tiered retry strategy (account limit vs platform overload)
- Windows encoding compatibility (GBK fallback)

## Quick Start

```bash
# Clone
git clone https://github.com/52op/c2r.git
cd c2r

# Install dependencies
uv sync

# Configure
cp .env.example .env
# Edit .env with your API key
```

### Using Zhipu GLM

Edit `.env`:

```env
GLM_API_BASE=https://open.bigmodel.cn/api/paas/v4
GLM_API_KEY=your_zhipu_api_key
GLM_DEFAULT_MODEL=glm-4.7-flash
```

Start the proxy:

```bash
uv run python glm2r.py
```

### Using Other OpenAI-Compatible APIs

Edit `.env`:

```env
UPSTREAM_BASE=https://api.openai.com/v1
UPSTREAM_API_KEY=sk-xxxx
PROXY_DEFAULT_MODEL=gpt-4o
```

Start the proxy:

```bash
uv run python c2r.py
```

## Configure Codex

Edit `~/.codex/config.toml`:

```toml
# Zhipu GLM
model_provider = "glm-proxy"
model = "glm-4.7-flash"

[model_providers.glm-proxy]
name = "GLM via c2r"
base_url = "http://localhost:18765/v1"
wire_api = "responses"
```

```toml
# Generic (OpenAI, DeepSeek, etc.)
model_provider = "c2r-proxy"
model = "gpt-4o"

[model_providers.c2r-proxy]
name = "OpenAI via c2r"
base_url = "http://localhost:18765/v1"
wire_api = "responses"
```

## Environment Variables

### glm2r.py

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `GLM_API_BASE` | Yes | - | Zhipu API endpoint |
| `GLM_API_KEY` | Yes | - | Zhipu API key |
| `GLM_DEFAULT_MODEL` | No | `glm-4.7-flash` | Default model |
| `PROXY_PORT` | No | `18765` | Proxy port |
| `PROXY_MAX_CONCURRENT` | No | `3` | Max concurrent requests |

### c2r.py

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `UPSTREAM_BASE` | Yes | - | Upstream API URL |
| `UPSTREAM_API_KEY` | Yes | - | Upstream API key |
| `PROXY_DEFAULT_MODEL` | No | `gpt-4o` | Default model |
| `PROXY_PORT` | No | `18765` | Proxy port |
| `PROXY_MAX_CONCURRENT` | No | `3` | Max concurrent requests |

## Architecture

```
Codex                    c2r proxy              Upstream API
  │                         │                        │
  │── POST /responses ────▶│                        │
  │   (Responses API)       │                        │
  │                         │── POST /chat/ ───────▶│
  │                         │   completions          │
  │                         │                        │
  │                         │◀── SSE stream ────────│
  │◀── SSE events ─────────│   (Chat Completions)   │
  │    (Responses API)      │                        │
```

## Acknowledgments

- [codex-glm-proxy](https://github.com/JichinX/codex-glm-proxy) — Inspiration and partial code reference for this project

## License

MIT
