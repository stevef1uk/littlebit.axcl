#!/usr/bin/env python3
"""OpenAI-compatible HTTP server (chat, streaming, tool calling) over m63_worker (7B 8K)."""

import argparse
import hmac
import json
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from tokenizers import Tokenizer

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from tool_protocol import parse, prepare  # noqa: E402

DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
MODEL_NAME = "qwen2.5-coder-7b-m6-8k"


def format_chatml(messages):
    """Render OpenAI-style messages into Qwen2.5 ChatML ending with assistant turn header."""
    if not messages or messages[0].get("role") != "system":
        msgs = [{"role": "system", "content": DEFAULT_SYSTEM}] + list(messages)
    else:
        msgs = list(messages)
    parts = []
    for m in msgs:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            content = "".join(
                p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
            )
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


class WorkerClient:
    """Thread-safe persistent subprocess client for m63_worker."""

    def __init__(self, worker_bin, npu_dir, tokenizer_path):
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.lock = threading.Lock()
        self.proc = subprocess.Popen(
            [worker_bin, "--npu-dir", npu_dir],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        self.meta = self._wait_ready()

    def _wait_ready(self):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.wait()
                raise RuntimeError(f"m63_worker exited before READY (rc={rc})")
            s = line.strip()
            if s.startswith("READY "):
                return json.loads(s[6:])
            if s.startswith("ERROR "):
                raise RuntimeError(s[6:])

    def generate(self, token_ids, max_tokens, on_delta=None):
        """Run one generation under lock; calls on_delta(text) per cycle if provided."""
        with self.lock:
            if self.proc.poll() is not None:
                raise RuntimeError(f"m63_worker not running (rc={self.proc.returncode})")
            cmd = f"GEN {max_tokens} " + " ".join(str(t) for t in token_ids) + "\n"
            self.proc.stdin.write(cmd)
            self.proc.stdin.flush()

            all_ids = []
            emitted_text = ""
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    rc = self.proc.wait()
                    raise RuntimeError(f"m63_worker closed unexpectedly (rc={rc})")
                s = line.strip()
                if s.startswith("CHUNK"):
                    ids = [int(x) for x in s.split()[1:]]
                    if ids:
                        all_ids.extend(ids)
                        if on_delta is not None:
                            full = self.tokenizer.decode(all_ids, skip_special_tokens=True)
                            clean = full.rstrip("\ufffd")
                            if len(clean) > len(emitted_text):
                                delta = clean[len(emitted_text):]
                                emitted_text = clean
                                on_delta(delta)
                elif s.startswith("DONE "):
                    stats = json.loads(s[5:])
                    text = self.tokenizer.decode(all_ids, skip_special_tokens=True)
                    if on_delta is not None and len(text) > len(emitted_text):
                        on_delta(text[len(emitted_text):])
                    return text, stats
                elif s.startswith("ERROR "):
                    raise RuntimeError(s[6:])

    def shutdown(self):
        with self.lock:
            if self.proc.poll() is None:
                try:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                except OSError:
                    pass
                try:
                    self.proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self.proc.terminate()
                    self.proc.wait(timeout=10)


def make_handler(worker, server_ref, api_key):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            sys.stderr.write(f"[http] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, code, obj):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _error(self, code, msg):
            etype = "invalid_request_error" if code < 500 else "server_error"
            self._send_json(code, {"error": {"message": msg, "type": etype}})

        def _check_auth(self):
            if api_key and not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + api_key):
                self._error(401, "Invalid API key")
                return False
            return True

        def do_GET(self):
            if not self._check_auth():
                return
            if self.path == "/health":
                alive = worker.proc.poll() is None
                self._send_json(
                    200 if alive else 503,
                    {"status": "ok" if alive else "failed", "model": MODEL_NAME, "worker": worker.meta},
                )
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": MODEL_NAME,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "littlebit.axcl",
                            }
                        ],
                    },
                )
            else:
                self._error(404, f"Unknown path: {self.path}")

        def do_POST(self):
            if not self._check_auth():
                return
            if self.path == "/shutdown":
                worker.shutdown()
                self._send_json(200, {"status": "shutting_down"})
                threading.Thread(target=server_ref[0].shutdown, daemon=True).start()
                return

            if self.path != "/v1/chat/completions":
                self._error(404, f"Unknown path: {self.path}")
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 2 * 1024 * 1024:
                    raise ValueError("Invalid Content-Length")
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(req, dict):
                    raise ValueError("Expected JSON object")
                if req.get("n", 1) != 1 or req.get("stop") or req.get("logprobs"):
                    raise ValueError("Unsupported generation option")
                max_tokens = req.get("max_completion_tokens", req.get("max_tokens", 256))
                if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
                    raise ValueError("Invalid token limit")
                stream = req.get("stream", False)
                if not isinstance(stream, bool):
                    raise ValueError("Invalid stream flag")

                if "messages" in req:
                    if not isinstance(req["messages"], list) or not req["messages"]:
                        raise ValueError("Messages required")
                    messages, allowed, required = prepare(req)
                    prompt_text = format_chatml(messages)
                elif "prompt" in req and isinstance(req["prompt"], str):
                    if req.get("tools") or req.get("tool_choice"):
                        raise ValueError("Tool calling requires 'messages'")
                    allowed, required = {}, False
                    prompt_text = req["prompt"]
                else:
                    raise ValueError("Request must include 'messages' or 'prompt'")
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                self._error(400, str(exc))
                return

            token_ids = worker.tokenizer.encode(prompt_text, add_special_tokens=True).ids
            max_ctx = int(worker.meta.get("max_context", 8191))
            if not token_ids or len(token_ids) >= max_ctx or len(token_ids) > 8176:
                self._error(400, f"Prompt tokens {len(token_ids)} exceed 8K context limit")
                return
            max_tokens = min(max_tokens, max_ctx - len(token_ids), 4096)

            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if not stream:
                try:
                    t0 = time.monotonic()
                    text, stats = worker.generate(token_ids, max_tokens)
                    wall_ms = round((time.monotonic() - t0) * 1000.0, 3)
                    finish_reason = "length" if stats["completion_tokens"] >= max_tokens else "stop"
                    call = parse(text, allowed, required, finish_reason)
                    if call:
                        finish_reason = "tool_calls"
                except ValueError as exc:
                    self._error(503, str(exc))
                    return
                except Exception as exc:
                    self._error(500, str(exc))
                    return

                stats["wall_ms"] = wall_ms
                msg = (
                    {"role": "assistant", "content": None, "tool_calls": [call]}
                    if call
                    else {"role": "assistant", "content": text}
                )
                self._send_json(
                    200,
                    {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": MODEL_NAME,
                        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                        "usage": {
                            "prompt_tokens": stats["prompt_tokens"],
                            "completion_tokens": stats["completion_tokens"],
                            "total_tokens": stats["prompt_tokens"] + stats["completion_tokens"],
                        },
                        "performance": stats,
                    },
                )
                return

            # Streaming SSE mode (when tools are active, buffer text until parse succeeds)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            disconnected = False

            def emit_sse(payload_obj):
                nonlocal disconnected
                if disconnected:
                    return
                try:
                    raw = f"data: {payload_obj if isinstance(payload_obj, str) else json.dumps(payload_obj)}\n\n".encode("utf-8")
                    self.wfile.write(raw)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    disconnected = True

            def emit_chunk(delta, finish=None, extra=None):
                obj = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL_NAME,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
                if extra:
                    obj.update(extra)
                emit_sse(obj)

            emit_chunk({"role": "assistant", "content": ""})
            try:
                t0 = time.monotonic()
                on_delta = None if allowed else (lambda d: emit_chunk({"content": d}) if d else None)
                text, stats = worker.generate(token_ids, max_tokens, on_delta=on_delta)
                stats["wall_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
                finish_reason = "length" if stats["completion_tokens"] >= max_tokens else "stop"
                call = parse(text, allowed, required, finish_reason)
                if call:
                    finish_reason = "tool_calls"
                    emit_chunk({"tool_calls": [dict(call, index=0)]})
                elif allowed and text:
                    emit_chunk({"content": text})

                emit_chunk(
                    {},
                    finish=finish_reason,
                    extra={
                        "usage": {
                            "prompt_tokens": stats["prompt_tokens"],
                            "completion_tokens": stats["completion_tokens"],
                            "total_tokens": stats["prompt_tokens"] + stats["completion_tokens"],
                        },
                        "performance": stats,
                    },
                )
                emit_sse("[DONE]")
            except Exception as exc:
                emit_sse({"error": {"message": str(exc), "type": "server_error"}})
                emit_sse("[DONE]")

    return Handler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--worker", default="./benchmarks/m63/m63_worker")
    ap.add_argument("--npu-dir", default="models/m63_7b_28l_m6_ctx8192")
    ap.add_argument(
        "--tokenizer",
        default="models/m63_7b_28l_m6_ctx8192/tokenizer/tokenizer.json",
    )
    args = ap.parse_args()

    api_key = os.environ.get("M63_API_KEY") or os.environ.get("M44C_API_KEY", "")
    worker = WorkerClient(args.worker, args.npu_dir, args.tokenizer)
    sys.stderr.write(f"[server] worker ready: {json.dumps(worker.meta)}\n")

    server_ref = [None]
    srv = ReusableThreadingHTTPServer((args.host, args.port), make_handler(worker, server_ref, api_key))
    server_ref[0] = srv

    def on_signal(signum, _frame):
        sys.stderr.write(f"[server] signal {signum}, shutting down...\n")
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    try:
        sys.stderr.write(f"[server] listening on http://{args.host}:{args.port}\n")
        srv.serve_forever()
    finally:
        worker.shutdown()
        srv.server_close()
        sys.stderr.write("[server] exited cleanly\n")


if __name__ == "__main__":
    main()
