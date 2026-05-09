# c2r

让 [OpenAI Codex](https://github.com/openai/codex) 使用智谱 GLM 或任何兼容 OpenAI Chat Completions 的 API。

c2r 是一个轻量代理，将 Codex 的 `/responses` 请求实时转换为 `/chat/completions` 格式，支持流式(SSE)和非流式模式。

## 两个脚本

| 脚本 | 用途 | 对接 |
|------|------|------|
| `glm2r.py` | 智谱专用 | 智谱 GLM API |
| `c2r.py` | 通用版 | OpenAI、DeepSeek、Moonshot、Ollama、vLLM 等 |

## 功能特性

- Responses API ↔ Chat Completions 格式双向转换
- 流式(SSE)和非流式支持
- 工具调用(function call)完整转换
- 连接池复用，减少 TLS 握手开销
- 并发控制，避免触发上游限流
- 429/5xx 自动重试，带随机抖动
- 分级重试策略（账户限流 vs 平台过载）
- Windows 编码兼容（GBK fallback）

## 快速开始

```bash
# 克隆
git clone https://github.com/52op/c2r.git
cd c2r

# 安装依赖
uv sync

# 配置
cp .env.example .env
# 编辑 .env，填入 API Key
```

### 使用智谱 GLM

编辑 `.env`：

```env
GLM_API_BASE=https://open.bigmodel.cn/api/paas/v4
GLM_API_KEY=your_zhipu_api_key
GLM_DEFAULT_MODEL=glm-4.7-flash
```

启动代理：

```bash
uv run python glm2r.py
```

### 使用其他 OpenAI 兼容 API

编辑 `.env`：

```env
UPSTREAM_BASE=https://api.openai.com/v1
UPSTREAM_API_KEY=sk-xxxx
PROXY_DEFAULT_MODEL=gpt-4o
```

启动代理：

```bash
uv run python c2r.py
```

## 配置 Codex

将 `~/.codex/config.toml` 修改为：

```toml
# 智谱专用
model_provider = "glm-proxy"
model = "glm-4.7-flash"

[model_providers.glm-proxy]
name = "GLM via c2r"
base_url = "http://localhost:18765/v1"
wire_api = "responses"
```

```toml
# 通用版
model_provider = "c2r-proxy"
model = "gpt-4o"

[model_providers.c2r-proxy]
name = "OpenAI via c2r"
base_url = "http://localhost:18765/v1"
wire_api = "responses"
```

## 环境变量

### glm2r.py

| 变量 | 必填 | 默认值 | 说明 |
|------|------|--------|------|
| `GLM_API_BASE` | 是 | - | 智谱 API 端点 |
| `GLM_API_KEY` | 是 | - | 智谱 API Key |
| `GLM_DEFAULT_MODEL` | 否 | `glm-4.7-flash` | 默认模型 |
| `PROXY_PORT` | 否 | `18765` | 代理端口 |
| `PROXY_MAX_CONCURRENT` | 否 | `3` | 最大并发数 |

### c2r.py

| 变量 | 必填 | 默认值 | 说明 |
|------|------|--------|------|
| `UPSTREAM_BASE` | 是 | - | 上游 API URL |
| `UPSTREAM_API_KEY` | 是 | - | 上游 API Key |
| `PROXY_DEFAULT_MODEL` | 否 | `gpt-4o` | 默认模型 |
| `PROXY_PORT` | 否 | `18765` | 代理端口 |
| `PROXY_MAX_CONCURRENT` | 否 | `3` | 最大并发数 |

## 架构

```
Codex                    c2r proxy                上游 API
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

## 致谢

- [codex-glm-proxy](https://github.com/JichinX/codex-glm-proxy) — 本项目的思路及部份代码参考了此项目

## License

MIT
