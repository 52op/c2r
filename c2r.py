#!/usr/bin/env python3
"""
OpenAI Responses API <-> 通用 OpenAI Chat Completions API 代理 (c2r: chat-to-responses)

将 Codex 发送的 /responses 请求转换为 OpenAI 兼容的 /chat/completions 格式，
支持任何兼容 OpenAI Chat Completions 接口的上游服务（OpenAI、DeepSeek、Moonshot、
Together AI、本地 Ollama/vLLM 等）。

支持流式(SSE)和非流式两种模式。

环境变量:
  UPSTREAM_BASE    (必填) 上游 API 基础 URL，如 https://api.openai.com/v1
  UPSTREAM_API_KEY (必填) 上游 API Key
  PROXY_PORT       (选填) 代理监听端口，默认 18765
  PROXY_DEFAULT_MODEL (选填) 默认模型，默认 gpt-4o
  PROXY_MAX_CONCURRENT (选填) 最大并发数，默认 3
"""

import json
import http.server
import socketserver
import http.client
import urllib.parse
import os
import sys
import logging
import time
import uuid
import random
import threading
import queue

from dotenv import load_dotenv

# 加载 .env 文件（优先级：当前目录 > 脚本所在目录）
load_dotenv()
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"), override=False)

sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, "reconfigure") else None

# ===== 配置 =====
UPSTREAM_BASE = os.environ.get("UPSTREAM_BASE", "")
UPSTREAM_API_KEY = os.environ.get("UPSTREAM_API_KEY", "")
PROXY_PORT = int(os.environ.get("PROXY_PORT", "18765"))
DEFAULT_MODEL = os.environ.get("PROXY_DEFAULT_MODEL", "gpt-4o")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("codex-c2r-proxy")

# 并发控制
MAX_CONCURRENT = int(os.environ.get("PROXY_MAX_CONCURRENT", "3"))
_request_semaphore = threading.Semaphore(MAX_CONCURRENT)

# 连接池
_conn_pool: queue.LifoQueue = queue.LifoQueue(maxsize=MAX_CONCURRENT * 2)

def _get_connection(conn_cls, host, timeout=300):
    """从池中获取可用连接，或新建一个。"""
    try:
        conn = _conn_pool.get_nowait()
        try:
            if conn.sock and conn.sock.fileno() != -1:
                return conn
        except (AttributeError, OSError):
            pass
        try:
            conn.close()
        except Exception:
            pass
    except queue.Empty:
        pass
    return conn_cls(host, timeout=timeout)

def _release_connection(conn):
    """归还连接到池中，池满则直接关闭。"""
    if conn is None:
        return
    try:
        _conn_pool.put_nowait(conn)
    except queue.Full:
        try:
            conn.close()
        except Exception:
            pass


def convert_responses_to_chat(body: dict) -> dict:
    """将 OpenAI Responses API 请求格式转换为 Chat Completions 格式。"""
    chat = {}

    # 模型原样透传，不映射
    chat["model"] = body.get("model", DEFAULT_MODEL)

    messages = []

    # instructions -> system 消息
    instructions = body.get("instructions")
    if instructions:
        messages.append({"role": "system", "content": instructions})

    # input 转换
    inp = body.get("input", [])
    if isinstance(inp, str):
        messages.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        for item in inp:
            if not isinstance(item, dict):
                continue

            item_type = item.get("type", "")

            if item_type == "message":
                role = item.get("role", "user")
                if role == "developer":
                    role = "system"

                content = item.get("content", "")
                if isinstance(content, list):
                    texts = []
                    for c in content:
                        if isinstance(c, dict):
                            if c.get("type") == "input_text":
                                texts.append(c.get("text", ""))
                            elif c.get("type") == "input_image":
                                url = c.get("image_url", "")
                                if url:
                                    texts.append(f"[图片: {url}]")
                    if texts:
                        messages.append({"role": role, "content": "\n".join(texts)})
                elif isinstance(content, str) and content:
                    messages.append({"role": role, "content": content})

            elif item_type == "function_call":
                call_id = item.get("call_id", item.get("id", f"call_{uuid.uuid4().hex[:24]}"))
                name = item.get("name", "")
                arguments = item.get("arguments", "{}")
                messages.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": arguments},
                    }],
                })

            elif item_type == "function_call_output":
                call_id = item.get("call_id", "")
                output = item.get("output", "")
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": output,
                })

    chat["messages"] = messages

    # 透传参数
    for key in ("temperature", "top_p", "max_tokens", "max_completion_tokens",
                "stream", "stop", "frequency_penalty", "presence_penalty",
                "n", "seed"):
        if key in body:
            val = body[key]
            if key == "max_completion_tokens":
                chat["max_tokens"] = val
            else:
                chat[key] = val

    # tools 转换（通用，不做过滤）
    tools_in = body.get("tools")
    if tools_in:
        chat_tools = []
        for tool in tools_in:
            if not isinstance(tool, dict):
                continue
            if "function" in tool:
                chat_tools.append(tool)
            elif "name" in tool:
                chat_tools.append({
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "parameters": tool.get("parameters", {"type": "object", "properties": {}}),
                    },
                })
        if chat_tools:
            chat["tools"] = chat_tools

    tool_choice = body.get("tool_choice")
    if tool_choice is not None:
        if isinstance(tool_choice, str):
            chat["tool_choice"] = tool_choice
        elif isinstance(tool_choice, dict):
            chat["tool_choice"] = tool_choice

    return chat


class StreamConverter:
    """将上游 Chat Completions SSE 流转换为 OpenAI Responses API SSE 事件流。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.seq = 0
        self.response_id = ""
        self.model = ""
        self.created = 0
        self.item_id = ""
        self.content_part_id = ""
        self.full_text = ""
        self.tool_calls = {}
        self.got_first_chunk = False

    def _next_seq(self) -> int:
        s = self.seq
        self.seq += 1
        return s

    def _sse(self, event_type: str, data: dict) -> bytes:
        """构造一条 SSE 事件。"""
        data["type"] = event_type
        return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")

    def convert_line(self, raw_line: bytes) -> list[bytes]:
        """转换一行 SSE 数据，返回要发送的事件列表。"""
        if not raw_line.startswith(b"data: "):
            return []

        payload = raw_line[6:].strip()
        if payload == b"[DONE]":
            return self._handle_done()

        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError:
            return []

        results = []

        # 首个 chunk：发送 response.created 等初始化事件
        if not self.got_first_chunk:
            self.got_first_chunk = True
            self.response_id = chunk.get("id", f"resp_{uuid.uuid4().hex[:24]}")
            if not self.response_id.startswith("resp_"):
                self.response_id = f"resp_{self.response_id}"
            self.model = chunk.get("model", "")
            self.created = chunk.get("created", int(time.time()))
            self.item_id = f"msg_{self.response_id}"
            self.content_part_id = f"cp_{self.response_id}"

            results.append(self._sse("response.created", {
                "sequence_number": self._next_seq(),
                "response": {
                    "id": self.response_id,
                    "object": "response",
                    "created_at": self.created,
                    "model": self.model,
                    "output": [],
                    "status": "in_progress",
                },
            }))

            results.append(self._sse("response.output_item.added", {
                "sequence_number": self._next_seq(),
                "output_index": 0,
                "item": {
                    "type": "message",
                    "id": self.item_id,
                    "status": "in_progress",
                    "role": "assistant",
                    "content": [],
                },
            }))

            results.append(self._sse("response.content_part.added", {
                "sequence_number": self._next_seq(),
                "output_index": 0,
                "content_index": 0,
                "item_id": self.item_id,
                "content_part": {"type": "output_text", "text": ""},
            }))

        # 处理 choices 中的 delta
        for choice in chunk.get("choices", []):
            delta = choice.get("delta", {})
            finish = choice.get("finish_reason")

            # 文本内容
            content = delta.get("content", "")
            if content:
                self.full_text += content
                results.append(self._sse("response.output_text.delta", {
                    "sequence_number": self._next_seq(),
                    "output_index": 0,
                    "content_index": 0,
                    "item_id": self.item_id,
                    "delta": content,
                    "logprobs": [],
                }))

            # reasoning_content（部分模型支持，如 DeepSeek、GLM-4.5+）
            reasoning = delta.get("reasoning_content", "")
            if reasoning:
                results.append(self._sse("response.reasoning_summary_text.delta", {
                    "sequence_number": self._next_seq(),
                    "output_index": 0,
                    "content_index": 0,
                    "item_id": self.item_id,
                    "delta": reasoning,
                }))

            # 工具调用
            for tc in delta.get("tool_calls", []):
                idx = tc.get("index", 0)
                tc_id = tc.get("id", "")
                fn = tc.get("function", {})
                tc_name = fn.get("name", "")
                tc_args = fn.get("arguments", "")

                if idx not in self.tool_calls:
                    self.tool_calls[idx] = {"id": tc_id, "name": tc_name, "arguments": ""}
                    output_idx = idx + (1 if self.full_text else 0) + 1

                    results.append(self._sse("response.output_item.added", {
                        "sequence_number": self._next_seq(),
                        "output_index": output_idx,
                        "item": {
                            "type": "function_call",
                            "id": f"fc_{tc_id}" if tc_id else f"fc_{uuid.uuid4().hex[:24]}",
                            "call_id": tc_id,
                            "name": tc_name,
                            "arguments": "",
                            "status": "in_progress",
                        },
                    }))

                if tc_id and not self.tool_calls[idx]["id"]:
                    self.tool_calls[idx]["id"] = tc_id
                if tc_args:
                    self.tool_calls[idx]["arguments"] += tc_args
                    effective_id = self.tool_calls[idx]["id"] or tc_id
                    output_idx = idx + (1 if self.full_text else 0) + 1
                    results.append(self._sse("response.function_call_arguments.delta", {
                        "sequence_number": self._next_seq(),
                        "output_index": output_idx,
                        "item_id": f"fc_{effective_id}",
                        "delta": tc_args,
                        "call_id": effective_id,
                    }))

            # finish_reason 处理
            if finish:
                if self.full_text:
                    results.append(self._sse("response.output_text.done", {
                        "sequence_number": self._next_seq(),
                        "output_index": 0,
                        "content_index": 0,
                        "item_id": self.item_id,
                        "text": self.full_text,
                    }))
                    results.append(self._sse("response.content_part.done", {
                        "sequence_number": self._next_seq(),
                        "output_index": 0,
                        "content_index": 0,
                        "item_id": self.item_id,
                        "content_part": {"type": "output_text", "text": self.full_text},
                    }))
                    results.append(self._sse("response.output_item.done", {
                        "sequence_number": self._next_seq(),
                        "output_index": 0,
                        "item": {
                            "type": "message",
                            "id": self.item_id,
                            "status": "completed",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": self.full_text}],
                        },
                    }))

                if finish == "tool_calls" and self.tool_calls:
                    for idx in sorted(self.tool_calls.keys()):
                        tc = self.tool_calls[idx]
                        tc_id = tc["id"]
                        tc_name = tc["name"]
                        tc_args = tc["arguments"]
                        output_idx = idx + (1 if self.full_text else 0) + 1

                        results.append(self._sse("response.function_call_arguments.done", {
                            "sequence_number": self._next_seq(),
                            "output_index": output_idx,
                            "item_id": f"fc_{tc_id}",
                            "arguments": tc_args,
                            "call_id": tc_id,
                        }))
                        results.append(self._sse("response.output_item.done", {
                            "sequence_number": self._next_seq(),
                            "output_index": output_idx,
                            "item": {
                                "type": "function_call",
                                "id": f"fc_{tc_id}",
                                "call_id": tc_id,
                                "name": tc_name,
                                "arguments": tc_args,
                                "status": "completed",
                            },
                        }))

        return results

    def _handle_done(self) -> list[bytes]:
        """处理流结束 [DONE]，发送 response.completed 事件。"""
        results = []

        outputs = []
        if self.full_text:
            outputs.append({
                "type": "message",
                "id": self.item_id,
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": self.full_text}],
            })
        for idx in sorted(self.tool_calls.keys()):
            tc = self.tool_calls[idx]
            outputs.append({
                "type": "function_call",
                "id": f"fc_{tc['id']}",
                "call_id": tc["id"],
                "name": tc["name"],
                "arguments": tc["arguments"],
                "status": "completed",
            })

        if self.response_id:
            results.append(self._sse("response.completed", {
                "sequence_number": self._next_seq(),
                "response": {
                    "id": self.response_id,
                    "object": "response",
                    "created_at": self.created,
                    "model": self.model,
                    "output": outputs,
                    "usage": {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                    },
                    "status": "completed",
                },
            }))

        results.append(b"data: [DONE]\n\n")
        return results


def convert_chat_to_responses(resp: dict) -> dict:
    """将 Chat Completions 非流式响应转换为 Responses API 格式。"""
    outputs = []

    for choice in resp.get("choices", []):
        msg = choice.get("message", {})
        content_text = msg.get("content", "") or ""
        reasoning = msg.get("reasoning_content", "")

        content_parts = []
        if reasoning:
            content_parts.append({"type": "reasoning_summary_text", "text": reasoning})
        if content_text:
            content_parts.append({"type": "output_text", "text": content_text})

        for tc in msg.get("tool_calls", []):
            fn = tc.get("function", {})
            outputs.append({
                "type": "function_call",
                "id": f"fc_{tc.get('id', '')}",
                "call_id": tc.get("id", ""),
                "name": fn.get("name", ""),
                "arguments": fn.get("arguments", "{}"),
                "status": "completed",
            })

        if content_parts:
            outputs.append({
                "type": "message",
                "id": f"msg_{resp.get('id', '')}",
                "status": "completed",
                "role": "assistant",
                "content": content_parts,
            })

    return {
        "id": resp.get("id", ""),
        "object": "response",
        "created_at": resp.get("created", 0),
        "model": resp.get("model", ""),
        "output": outputs,
        "usage": resp.get("usage", {}),
        "status": "completed",
    }


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class ProxyHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        log.info(fmt, *args)

    def do_GET(self):
        if self.path == "/health" or self.path == "/":
            self._json_response(200, {"status": "ok", "proxy": "codex-c2r"})
        elif self.path in ("/v1/models", "/v4/models"):
            self._json_response(200, {"object": "list", "data": []})
        else:
            self._json_response(404, {"error": "Not Found"})

    def do_POST(self):
        if self.path.endswith("/responses"):
            self._handle_responses()
        elif self.path.endswith("/chat/completions"):
            self._forward_raw()
        else:
            self._json_response(404, {"error": "Not Found"})

    # ---- Responses API 处理 ----

    def _handle_responses(self):
        try:
            raw = self._read_body()
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = raw.decode("gbk", errors="replace")
            body = json.loads(text)
            log.info(f"[请求] model={body.get('model')} stream={body.get('stream', False)}")

            chat_body = convert_responses_to_chat(body)
            is_stream = body.get("stream", False)
            log.info(f"[转换] model={chat_body['model']} stream={is_stream} "
                     f"messages={len(chat_body['messages'])} "
                     f"tools={len(chat_body.get('tools', []))}")

            self._forward_to_upstream(chat_body, is_stream)

        except json.JSONDecodeError as e:
            log.error(f"JSON 解析失败: {e}")
            self._json_response(400, {"error": f"Invalid JSON: {e}"})
        except Exception as e:
            log.error(f"处理 /responses 失败: {type(e).__name__}: {e}", exc_info=True)
            self._json_response(500, {"error": f"{type(e).__name__}: {e}"})

    def _forward_to_upstream(self, chat_body: dict, is_stream: bool):
        """将请求转发到上游 API，支持 429/5xx 自动重试（带抖动、并发控制和连接池）。"""
        url_parts = urllib.parse.urlparse(UPSTREAM_BASE)
        use_ssl = url_parts.scheme == "https"
        conn_cls = http.client.HTTPSConnection if use_ssl else http.client.HTTPConnection

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {UPSTREAM_API_KEY}",
        }
        if is_stream:
            headers["Accept"] = "text/event-stream"

        endpoint = f"{url_parts.path}/chat/completions"
        payload = json.dumps(chat_body, ensure_ascii=False).encode("utf-8")

        max_retries = 3
        base_delays = [2, 5, 10]

        for attempt in range(max_retries + 1):
            conn = None
            log.info(f"[转发] {url_parts.netloc}{endpoint} stream={is_stream} "
                     f"(尝试 {attempt + 1}/{max_retries + 1}, 可用并发槽={_request_semaphore._value})")

            action = None
            try:
                with _request_semaphore:
                    conn = _get_connection(conn_cls, url_parts.netloc, timeout=300)
                    conn.request("POST", endpoint, body=payload, headers=headers)
                    resp = conn.getresponse()

                    # 成功
                    if resp.status == 200:
                        if is_stream:
                            self._stream_response(resp, conn)
                        else:
                            try:
                                self._non_stream_response(resp, conn)
                                _release_connection(conn)
                            except Exception:
                                conn.close()
                                raise
                        return

                    # 读取错误响应
                    error_body = resp.read().decode(errors="replace")
                    is_retryable = resp.status == 429 or resp.status >= 500

                    if is_retryable and attempt < max_retries:
                        delay = base_delays[min(attempt, len(base_delays) - 1)]
                        # 添加 ±25% 随机抖动
                        jitter = delay * random.uniform(-0.25, 0.25)
                        delay = max(0.5, delay + jitter)
                        log.warning(f"上游 {resp.status}，{delay:.1f}s后重试: {error_body[:200]}")
                        action = ("retry", delay)
                    elif is_retryable:
                        log.error(f"上游重试耗尽 {resp.status}: {error_body[:500]}")
                        action = ("fail", resp.status, error_body)
                    else:
                        log.error(f"上游错误 {resp.status}: {error_body[:500]}")
                        action = ("fail", resp.status, error_body)

            except (ConnectionError, TimeoutError, OSError) as e:
                action = ("error", e)

            # 信号量已释放，在信号量外处理
            if action is None:
                return

            kind = action[0]
            if kind == "retry":
                conn.close()
                time.sleep(action[1])
                continue
            elif kind == "fail":
                _, status, body = action
                self._json_response(status, {"error": body})
                conn.close()
                return
            elif kind == "error":
                e = action[1]
                if conn:
                    try:
                        conn.close()
                    except Exception:
                        pass
                if attempt < max_retries:
                    delay = base_delays[min(attempt, len(base_delays) - 1)]
                    jitter = delay * random.uniform(-0.25, 0.25)
                    delay = max(0.5, delay + jitter)
                    log.warning(f"连接异常，{delay:.1f}s后重试: {e}")
                    time.sleep(delay)
                    continue
                raise

    def _non_stream_response(self, resp, conn):
        """处理非流式响应（连接由调用方管理）。"""
        body_bytes = resp.read()

        content_type = resp.getheader("Content-Type", "")
        encoding = "utf-8"
        if "charset=" in content_type:
            encoding = content_type.split("charset=")[-1].split(";")[0].strip()

        try:
            body_str = body_bytes.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            body_str = body_bytes.decode("utf-8", errors="replace")

        upstream_resp = json.loads(body_str)
        log.info(f"[上游响应] id={upstream_resp.get('id')} model={upstream_resp.get('model')}")

        converted = convert_chat_to_responses(upstream_resp)
        log.info(f"[转换响应] output_items={len(converted.get('output', []))}")

        self._json_response(200, converted)

    def _stream_response(self, resp, conn):
        """处理流式 SSE 响应（批量 flush，每轮 read 只写一次）。"""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        converter = StreamConverter()
        chunk_count = 0
        buf = b""

        try:
            while True:
                chunk = resp.read(16384)
                if not chunk:
                    break
                buf += chunk

                write_buf = b""

                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.strip()
                    if not line:
                        continue

                    try:
                        events = converter.convert_line(line)
                    except Exception as e:
                        log.error(f"行转换失败: {e}, line[:100]={line[:100]}")
                        continue

                    for ev in events:
                        write_buf += ev
                        chunk_count += 1

                if write_buf:
                    try:
                        self.wfile.write(write_buf)
                        self.wfile.flush()
                    except BrokenPipeError:
                        log.warning("客户端断开连接")
                        return

            if buf.strip():
                try:
                    events = converter.convert_line(buf.strip())
                    write_buf = b""
                    for ev in events:
                        write_buf += ev
                        chunk_count += 1
                    if write_buf:
                        self.wfile.write(write_buf)
                        self.wfile.flush()
                except BrokenPipeError:
                    return
                except Exception as e:
                    log.error(f"尾部数据处理失败: {e}")

            log.info(f"[流完成] 发送了 {chunk_count} 个 SSE 事件")

        except Exception as e:
            log.error(f"流式处理异常: {type(e).__name__}: {e}", exc_info=True)
        finally:
            conn.close()

    # ---- 直接转发 ----

    def _forward_raw(self):
        """直接转发 /chat/completions 请求（不经转换，带并发控制、重试和连接池）。"""
        conn = None
        try:
            raw = self._read_body()
            url_parts = urllib.parse.urlparse(UPSTREAM_BASE)
            use_ssl = url_parts.scheme == "https"
            conn_cls = http.client.HTTPSConnection if use_ssl else http.client.HTTPConnection

            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {UPSTREAM_API_KEY}",
            }

            endpoint = f"{url_parts.path}/chat/completions"
            max_retries = 3
            base_delays = [2, 5, 10]

            for attempt in range(max_retries + 1):
                conn = None
                action = None
                resp_status = None
                resp_body = None
                try:
                    with _request_semaphore:
                        conn = _get_connection(conn_cls, url_parts.netloc, timeout=300)
                        conn.request("POST", endpoint, body=raw, headers=headers)
                        resp = conn.getresponse()
                        resp_body = resp.read()
                        resp_status = resp.status

                        if resp.status == 200 or (resp.status != 429 and resp.status < 500):
                            action = "success"
                        elif resp.status == 429 or resp.status >= 500:
                            if attempt < max_retries:
                                delay = base_delays[min(attempt, len(base_delays) - 1)]
                                jitter = delay * random.uniform(-0.25, 0.25)
                                delay = max(0.5, delay + jitter)
                                log.warning(f"直接转发 {resp.status}，{delay:.1f}s后重试")
                                action = ("retry", delay)
                            else:
                                action = "fail"
                        else:
                            action = "fail"

                except (ConnectionError, TimeoutError, OSError) as e:
                    action = ("error", e)

                if action == "success":
                    self.send_response(resp_status)
                    self.send_header("Content-Type", resp.getheader("Content-Type", "application/json"))
                    self.send_header("Content-Length", str(len(resp_body)))
                    self.end_headers()
                    self.wfile.write(resp_body)
                    _release_connection(conn)
                    return
                elif action == "fail":
                    self.send_response(resp_status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp_body)))
                    self.end_headers()
                    self.wfile.write(resp_body)
                    conn.close()
                    return
                elif isinstance(action, tuple):
                    kind = action[0]
                    if kind == "retry":
                        conn.close()
                        time.sleep(action[1])
                        continue
                    elif kind == "error":
                        e = action[1]
                        if conn:
                            try:
                                conn.close()
                            except Exception:
                                pass
                        if attempt < max_retries:
                            delay = base_delays[min(attempt, len(base_delays) - 1)]
                            jitter = delay * random.uniform(-0.25, 0.25)
                            delay = max(0.5, delay + jitter)
                            log.warning(f"直接转发连接异常，{delay:.1f}s后重试: {e}")
                            time.sleep(delay)
                            continue
                        raise

        except Exception as e:
            log.error(f"直接转发失败: {e}")
            self._json_response(500, {"error": str(e)})

    # ---- 工具方法 ----

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(length) if length > 0 else b""

    def _json_response(self, status: int, data: dict):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)


def main():
    if not UPSTREAM_BASE:
        log.error("请设置 UPSTREAM_BASE 环境变量或在 .env 文件中配置")
        log.error("  UPSTREAM_BASE=https://api.openai.com/v1")
        sys.exit(1)
    if not UPSTREAM_API_KEY:
        log.error("请设置 UPSTREAM_API_KEY 环境变量或在 .env 文件中配置")
        log.error("  UPSTREAM_API_KEY=sk-xxxx")
        sys.exit(1)

    with ThreadingHTTPServer(("", PROXY_PORT), ProxyHandler) as httpd:
        log.info(f"=" * 60)
        log.info(f"Codex-C2R 代理已启动")
        log.info(f"  监听端口: {PROXY_PORT}")
        log.info(f"  上游 API: {UPSTREAM_BASE}")
        log.info(f"  默认模型: {DEFAULT_MODEL}")
        log.info(f"  并发上限: {MAX_CONCURRENT} (可通过 PROXY_MAX_CONCURRENT 调整)")
        log.info(f"  Codex 配置: base_url = \"http://localhost:{PROXY_PORT}/v1\"")
        log.info(f"              wire_api = \"responses\"")
        log.info(f"=" * 60)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            log.info("正在关闭...")


if __name__ == "__main__":
    main()
