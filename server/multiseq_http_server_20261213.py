#!/usr/bin/env python3
"""Persistent OpenAI-compatible streaming HTTP service for the multiseq
continuous-batching, depth-2 pipeline scheduler.

Separate implementation: does not modify existing HTTP services or baselines.
"""

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import queue
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid

from tokenizers import Tokenizer


DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
DEFAULT_EOS_TOKENS = (151645, 151643)


def format_chatml(messages):
    """Render OpenAI-style messages into Qwen2.5 ChatML ending with assistant header."""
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
                p.get("text", "")
                for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            )
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def percentile(values, p):
    if not values:
        return 0.0
    s = sorted(values)
    idx = p * (len(s) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def client_disconnected(sock):
    """Non-blocking check whether the client TCP peer has closed the connection."""
    try:
        r, _, _ = select.select([sock], [], [], 0.0)
        if r:
            data = sock.recv(1, socket.MSG_PEEK)
            if len(data) == 0:
                return True
    except OSError:
        return True
    return False


class NodeHealthMonitor:
    """Background poller for per-node CPU% and temperature (never blocks HTTP)."""

    def __init__(self, hosts, interval_s=5.0):
        self.hosts = hosts  # list of (name, ssh_target_or_local)
        self.interval_s = interval_s
        self._lock = threading.Lock()
        self._snapshot = {}
        self._prev_cpu = {}
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if not self.hosts:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def snapshot(self):
        with self._lock:
            return dict(self._snapshot)

    def _poll_one(self, name, target):
        cmd = (
            "vcgencmd measure_temp 2>/dev/null || echo 'temp=0.0'; "
            "head -1 /proc/stat; "
            "awk '/MemAvailable:/ {print $2}' /proc/meminfo"
        )
        try:
            if target == "local":
                out = subprocess.check_output(
                    ["bash", "-c", cmd], text=True, timeout=3
                )
            else:
                out = subprocess.check_output(
                    [
                        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3",
                        target, cmd,
                    ],
                    text=True, timeout=5,
                )
            lines = out.strip().splitlines()
            temp_str = lines[0].split("=")[-1].split("'")[0]
            temp_c = float(temp_str)
            parts = [int(x) for x in lines[1].split()[1:]]
            idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
            total = sum(parts)
            avail_kib = int(lines[2]) if len(lines) > 2 else 0

            cpu_pct = 0.0
            if name in self._prev_cpu:
                pi, pt = self._prev_cpu[name]
                dt = total - pt
                di = idle - pi
                if dt > 0:
                    cpu_pct = round(100.0 * (dt - di) / dt, 1)
            self._prev_cpu[name] = (idle, total)
            return {
                "temp_c": temp_c,
                "cpu_pct": cpu_pct,
                "mem_available_kib": avail_kib,
                "ts": time.time(),
            }
        except Exception as exc:
            return {"error": str(exc), "ts": time.time()}

    def _loop(self):
        while not self._stop.is_set():
            snap = {}
            for name, target in self.hosts:
                if self._stop.is_set():
                    break
                snap[name] = self._poll_one(name, target)
            with self._lock:
                self._snapshot = snap
            self._stop.wait(self.interval_s)


class SchedulerBridge:
    """Thread-safe bridge between HTTP handler threads and the persistent C++
    multiseq-pipeline-daemon subprocess."""

    def __init__(self, daemon_bin, replicas, tokenizer_path, *,
                 pipeline_depth=2, prefill_chunk=16, max_batch_tokens=16,
                 max_active_slots=0, max_queue=32, policy="fifo",
                 model_id="qwen2.5-coder-7b-int4", eos_tokens=DEFAULT_EOS_TOKENS):
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.model_id = model_id
        self.eos_tokens = list(eos_tokens)
        self.start_time = time.monotonic()

        cmd = [
            daemon_bin,
            "--pipeline-depth", str(pipeline_depth),
            "--prefill-chunk", str(prefill_chunk),
            "--max-batch-tokens", str(max_batch_tokens),
            "--max-queue", str(max_queue),
            "--policy", policy,
        ]
        if max_active_slots > 0:
            cmd.extend(["--max-active-slots", str(max_active_slots)])
        for rep in replicas:
            cmd.extend(["--replica", rep])

        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._pending = {}  # req_id -> queue.Queue
        self._active_ids = set()
        self._queued_ids = set()
        self._recent_records = deque(maxlen=2000)
        self._total_completed = 0
        self._total_cancelled = 0
        self._total_errors = 0
        self._total_gen_tokens = 0
        self._shutting_down = False

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )

        # Wait for ready banner.
        ready_line = self.proc.stdout.readline()
        if not ready_line:
            raise RuntimeError("multiseq-pipeline-daemon exited before ready")
        self.meta = json.loads(ready_line)
        if self.meta.get("event") != "ready":
            raise RuntimeError(f"unexpected daemon banner: {self.meta}")

        self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader_thread.start()

    def is_alive(self):
        return self.proc.poll() is None and not self._shutting_down

    def _send_cmd(self, line):
        with self._write_lock:
            if self.proc.poll() is not None:
                raise RuntimeError("scheduler daemon is not running")
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()

    def submit(self, req_id, prompt_ids, max_tokens, eos_tokens=None):
        q = queue.Queue()
        with self._state_lock:
            if not self.is_alive():
                raise RuntimeError("scheduler daemon unavailable")
            self._pending[req_id] = q
            self._queued_ids.add(req_id)

        eos = self.eos_tokens if eos_tokens is None else list(eos_tokens)
        eos_csv = ",".join(str(x) for x in eos) if eos else "-"
        tok_csv = ",".join(str(x) for x in prompt_ids)
        try:
            self._send_cmd(f"SUBMIT {req_id} {int(max_tokens)} {eos_csv} {tok_csv}")
        except Exception:
            with self._state_lock:
                self._pending.pop(req_id, None)
                self._queued_ids.discard(req_id)
            raise
        return q

    def cancel(self, req_id):
        try:
            self._send_cmd(f"CANCEL {req_id}")
        except Exception:
            pass

    def _reader_loop(self):
        try:
            for raw in self.proc.stdout:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    ev = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                etype = ev.get("event")
                if etype == "bye":
                    break
                rid = ev.get("req_id", "")
                with self._state_lock:
                    q = self._pending.get(rid)
                    if etype == "admit":
                        self._queued_ids.discard(rid)
                        self._active_ids.add(rid)
                    elif etype == "token":
                        self._total_gen_tokens += 1
                    elif etype == "done":
                        self._queued_ids.discard(rid)
                        self._active_ids.discard(rid)
                        self._total_completed += 1
                        self._recent_records.append(ev)
                        self._pending.pop(rid, None)
                    elif etype == "cancelled":
                        self._queued_ids.discard(rid)
                        self._active_ids.discard(rid)
                        self._total_cancelled += 1
                        self._recent_records.append(ev)
                        self._pending.pop(rid, None)
                    elif etype == "error":
                        self._queued_ids.discard(rid)
                        self._active_ids.discard(rid)
                        self._total_errors += 1
                        self._recent_records.append(ev)
                        self._pending.pop(rid, None)
                if q is not None:
                    q.put(ev)
        finally:
            # Wake any blocked HTTP handlers if daemon died unexpectedly.
            with self._state_lock:
                for rid, q in list(self._pending.items()):
                    q.put({
                        "event": "error",
                        "req_id": rid,
                        "code": "daemon_exited",
                        "status": 503,
                        "message": "scheduler daemon exited",
                    })
                self._pending.clear()
                self._active_ids.clear()
                self._queued_ids.clear()

    def stats(self):
        with self._state_lock:
            done_recs = [r for r in self._recent_records if r.get("event") == "done"]
            ttfts = [r["ttft_ms"] for r in done_recs]
            tpots = [r["tpot_ms"] for r in done_recs if r.get("completion_tokens", 0) > 1]
            completes = [r["complete_ms"] for r in done_recs]
            queues = [r["queue_ms"] for r in done_recs]
            uptime_s = max(1e-6, time.monotonic() - self.start_time)
            return {
                "daemon_alive": self.is_alive(),
                "active_requests": len(self._active_ids),
                "queued_requests": len(self._queued_ids),
                "max_queue": self.meta.get("max_queue", 0),
                "total_completed": self._total_completed,
                "total_cancelled": self._total_cancelled,
                "total_errors": self._total_errors,
                "total_gen_tokens": self._total_gen_tokens,
                "uptime_s": round(uptime_s, 2),
                "agg_tok_s": round(self._total_gen_tokens / uptime_s, 3),
                "mean_queue_ms": round(sum(queues) / len(queues), 2) if queues else 0.0,
                "mean_ttft_ms": round(sum(ttfts) / len(ttfts), 2) if ttfts else 0.0,
                "p95_ttft_ms": round(percentile(ttfts, 0.95), 2) if ttfts else 0.0,
                "mean_tpot_ms": round(sum(tpots) / len(tpots), 2) if tpots else 0.0,
                "mean_complete_ms": round(sum(completes) / len(completes), 2) if completes else 0.0,
                "p95_complete_ms": round(percentile(completes, 0.95), 2) if completes else 0.0,
                "config": self.meta,
            }

    def shutdown(self):
        self._shutting_down = True
        try:
            self._send_cmd("SHUTDOWN")
        except Exception:
            pass
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        self._reader_thread.join(timeout=2.0)


def make_handler(bridge: SchedulerBridge, monitor: NodeHealthMonitor):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            sys.stderr.write(f"[http] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, status, payload, req_id=None):
            body = json.dumps(payload).encode("utf-8")
            self.close_connection = True
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            if req_id:
                self.send_header("X-Request-Id", req_id)
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def _send_error(self, status, message, err_type, code, req_id):
            self._send_json(
                status,
                {
                    "error": {
                        "message": message,
                        "type": err_type,
                        "code": code,
                        "request_id": req_id,
                    }
                },
                req_id=req_id,
            )

        def do_GET(self):
            req_id = f"req-{uuid.uuid4().hex[:12]}"
            if self.path == "/health":
                st = bridge.stats()
                st["status"] = "ok" if st["daemon_alive"] else "degraded"
                st["model"] = bridge.model_id
                st["nodes"] = monitor.snapshot()
                code = 200 if st["daemon_alive"] else 503
                self._send_json(code, st, req_id=req_id)
                return

            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": bridge.model_id,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "littlebit",
                            }
                        ],
                    },
                    req_id=req_id,
                )
                return

            self._send_error(404, f"unknown path: {self.path}", "invalid_request_error", "not_found", req_id)

        def do_POST(self):
            req_id = self.headers.get("X-Request-Id") or f"req-{uuid.uuid4().hex[:12]}"
            if self.path.startswith("/v1/requests/") and self.path.endswith("/cancel"):
                target_id = self.path[len("/v1/requests/") : -len("/cancel")]
                if not target_id:
                    self._send_error(400, "missing request id", "invalid_request_error", "bad_request", req_id)
                    return
                bridge.cancel(target_id)
                self._send_json(200, {"status": "cancel_requested", "request_id": target_id}, req_id=req_id)
                return

            if self.path not in ("/v1/chat/completions", "/v1/completions"):
                self._send_error(404, f"unknown path: {self.path}", "invalid_request_error", "not_found", req_id)
                return

            is_chat = self.path == "/v1/chat/completions"
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length) if length > 0 else b""
                body = json.loads(raw_body.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object")
            except Exception as exc:
                self._send_error(400, f"invalid JSON: {exc}", "invalid_request_error", "bad_json", req_id)
                return

            max_tokens = body.get("max_tokens", 128)
            stream = bool(body.get("stream", False))
            stop_seqs = body.get("stop")
            if isinstance(stop_seqs, str):
                stop_seqs = [stop_seqs]
            elif stop_seqs is None:
                stop_seqs = []
            elif not isinstance(stop_seqs, list):
                self._send_error(400, "stop must be string or list", "invalid_request_error", "bad_stop", req_id)
                return

            if not isinstance(max_tokens, int) or max_tokens <= 0:
                self._send_error(400, "max_tokens must be a positive integer", "invalid_request_error", "bad_max_tokens", req_id)
                return

            # Tokenize prompt.
            try:
                if is_chat:
                    messages = body.get("messages")
                    if not isinstance(messages, list) or not messages:
                        raise ValueError("messages must be a non-empty list")
                    prompt_text = format_chatml(messages)
                    prompt_ids = bridge.tokenizer.encode(prompt_text).ids
                else:
                    prompt = body.get("prompt")
                    if isinstance(prompt, str) and prompt:
                        prompt_ids = bridge.tokenizer.encode(prompt).ids
                    elif isinstance(prompt, list) and prompt and all(isinstance(x, int) for x in prompt):
                        prompt_ids = list(prompt)
                    else:
                        raise ValueError("prompt must be a non-empty string or list of token IDs")
            except Exception as exc:
                self._send_error(400, str(exc), "invalid_request_error", "bad_prompt", req_id)
                return

            max_pos = bridge.meta.get("max_pos", 512)
            if len(prompt_ids) == 0 or len(prompt_ids) >= max_pos:
                self._send_error(
                    400,
                    f"prompt length {len(prompt_ids)} out of range (max_pos={max_pos})",
                    "invalid_request_error",
                    "context_length_exceeded",
                    req_id,
                )
                return

            try:
                ev_q = bridge.submit(req_id, prompt_ids, max_tokens)
            except Exception as exc:
                self._send_error(503, str(exc), "server_error", "daemon_unavailable", req_id)
                return

            created = int(time.time())
            generated_ids = []
            token_ts_ms = []
            prev_text = ""
            admit_info = {}
            prefill_start_ms = None
            prefill_done_ms = None
            first_token_ms = None
            sse_started = False

            def start_sse():
                nonlocal sse_started
                if sse_started:
                    return
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("X-Request-Id", req_id)
                self.end_headers()
                sse_started = True

            def write_sse(payload_str):
                self.wfile.write(f"data: {payload_str}\n\n".encode("utf-8"))
                self.wfile.flush()

            try:
                while True:
                    # Periodically check for client disconnect while queued/prefilling.
                    try:
                        ev = ev_q.get(timeout=0.1)
                    except queue.Empty:
                        if client_disconnected(self.connection):
                            bridge.cancel(req_id)
                            return
                        continue

                    etype = ev.get("event")
                    if etype == "error":
                        status = int(ev.get("status", 500))
                        code = ev.get("code", "internal_error")
                        err_type = "server_overloaded" if status == 429 else "invalid_request_error" if status == 400 else "server_error"
                        if not sse_started:
                            self._send_error(status, ev.get("message", code), err_type, code, req_id)
                        else:
                            write_sse(json.dumps({"error": ev}))
                            write_sse("[DONE]")
                        return

                    if etype == "admit":
                        admit_info = ev
                        continue

                    if etype == "prefill_start":
                        prefill_start_ms = ev.get("ts_ms")
                        continue

                    if etype == "prefill_done":
                        prefill_done_ms = ev.get("ts_ms")
                        continue

                    if etype == "token":
                        if client_disconnected(self.connection):
                            bridge.cancel(req_id)
                            return
                        tok = int(ev["token"])
                        ts = ev.get("ts_ms")
                        if first_token_ms is None:
                            first_token_ms = ts
                        generated_ids.append(tok)
                        token_ts_ms.append(ts)

                        if tok in bridge.eos_tokens:
                            continue

                        cur_text = bridge.tokenizer.decode(generated_ids, skip_special_tokens=True)
                        delta = cur_text[len(prev_text):]
                        prev_text = cur_text

                        # Check user-supplied stop strings.
                        hit_stop = False
                        for st in stop_seqs:
                            if st and st in cur_text:
                                cut = cur_text.index(st)
                                delta = cur_text[:cut][len(prev_text) - len(delta):]
                                prev_text = cur_text[:cut]
                                hit_stop = True
                                break

                        if stream:
                            start_sse()
                            if delta:
                                if is_chat:
                                    chunk = {
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": bridge.model_id,
                                        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                                    }
                                else:
                                    chunk = {
                                        "id": req_id,
                                        "object": "text_completion",
                                        "created": created,
                                        "model": bridge.model_id,
                                        "choices": [{"index": 0, "text": delta, "finish_reason": None}],
                                    }
                                write_sse(json.dumps(chunk))

                        if hit_stop:
                            bridge.cancel(req_id)
                            if stream:
                                start_sse()
                                end_chunk = {
                                    "id": req_id,
                                    "object": "chat.completion.chunk" if is_chat else "text_completion",
                                    "created": created,
                                    "model": bridge.model_id,
                                    "choices": [{"index": 0, "delta": {} if is_chat else None, "text": "" if not is_chat else None, "finish_reason": "stop"}],
                                }
                                if is_chat:
                                    end_chunk["choices"][0].pop("text", None)
                                else:
                                    end_chunk["choices"][0].pop("delta", None)
                                write_sse(json.dumps(end_chunk))
                                write_sse("[DONE]")
                            else:
                                self._send_non_streaming(
                                    is_chat, req_id, created, prev_text, "stop",
                                    len(prompt_ids), len(generated_ids),
                                    {
                                        "token_ids": generated_ids,
                                        "token_timestamps_ms": token_ts_ms,
                                        "admit": admit_info,
                                        "prefill_start_ms": prefill_start_ms,
                                        "prefill_done_ms": prefill_done_ms,
                                        "first_token_ms": first_token_ms,
                                        "stopped_by": "stop_sequence",
                                    },
                                )
                            return
                        continue

                    if etype == "cancelled":
                        if not sse_started:
                            self._send_error(499, "request cancelled", "cancelled", ev.get("phase", "cancelled"), req_id)
                        else:
                            write_sse("[DONE]")
                        return

                    if etype == "done":
                        finish_reason = ev.get("finish_reason", "length")
                        obs = {
                            "replica": ev.get("replica"),
                            "slot": ev.get("slot"),
                            "arrive_ms": ev.get("arrive_ms"),
                            "admit_ms": ev.get("admit_ms"),
                            "queue_ms": ev.get("queue_ms"),
                            "prefill_start_ms": ev.get("prefill_start_ms"),
                            "prefill_done_ms": ev.get("prefill_done_ms"),
                            "ttft_ms": ev.get("ttft_ms"),
                            "tpot_ms": ev.get("tpot_ms"),
                            "complete_ms": ev.get("complete_ms"),
                            "token_timestamps_ms": token_ts_ms,
                            "token_ids": ev.get("token_ids", generated_ids),
                        }
                        if stream:
                            start_sse()
                            if is_chat:
                                end_chunk = {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": bridge.model_id,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                                    "usage": {
                                        "prompt_tokens": ev.get("prompt_tokens", len(prompt_ids)),
                                        "completion_tokens": ev.get("completion_tokens", len(generated_ids)),
                                        "total_tokens": ev.get("prompt_tokens", len(prompt_ids)) + ev.get("completion_tokens", len(generated_ids)),
                                    },
                                    "x_littlebit": obs,
                                }
                            else:
                                end_chunk = {
                                    "id": req_id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": bridge.model_id,
                                    "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
                                    "usage": {
                                        "prompt_tokens": ev.get("prompt_tokens", len(prompt_ids)),
                                        "completion_tokens": ev.get("completion_tokens", len(generated_ids)),
                                        "total_tokens": ev.get("prompt_tokens", len(prompt_ids)) + ev.get("completion_tokens", len(generated_ids)),
                                    },
                                    "x_littlebit": obs,
                                }
                            write_sse(json.dumps(end_chunk))
                            write_sse("[DONE]")
                        else:
                            self._send_non_streaming(
                                is_chat, req_id, created, prev_text, finish_reason,
                                ev.get("prompt_tokens", len(prompt_ids)),
                                ev.get("completion_tokens", len(generated_ids)),
                                obs,
                            )
                        return
            except (BrokenPipeError, ConnectionResetError, OSError):
                # Client dropped connection: immediately cancel in scheduler so
                # KV-cache slot and compute are released at the next step.
                bridge.cancel(req_id)
                return

        def _send_non_streaming(self, is_chat, req_id, created, text, finish_reason,
                                prompt_tokens, completion_tokens, obs):
            if is_chat:
                payload = {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": bridge.model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                    "x_littlebit": obs,
                }
            else:
                payload = {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": bridge.model_id,
                    "choices": [
                        {
                            "index": 0,
                            "text": text,
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                    "x_littlebit": obs,
                }
            self._send_json(200, payload, req_id=req_id)

    return Handler


def main():
    ap = argparse.ArgumentParser(
        description="Persistent OpenAI-compatible streaming HTTP server for multiseq pipeline scheduler"
    )
    ap.add_argument("--daemon-bin", required=True, help="Path to multiseq-pipeline-daemon binary")
    ap.add_argument("--replica", action="append", required=True, help="Comma-separated stage endpoints (repeatable)")
    ap.add_argument("--tokenizer", required=True, help="Path to tokenizer.json")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18890)
    ap.add_argument("--model-id", default="qwen2.5-coder-7b-int4")
    ap.add_argument("--pipeline-depth", type=int, default=2)
    ap.add_argument("--prefill-chunk", type=int, default=16)
    ap.add_argument("--max-batch-tokens", type=int, default=16)
    ap.add_argument("--max-active-slots", type=int, default=4)
    ap.add_argument("--max-queue", type=int, default=32)
    ap.add_argument("--policy", default="fifo", choices=["fifo", "sjf"])
    ap.add_argument(
        "--node-health",
        action="append",
        default=[],
        help="Optional name=ssh_target (or name=local) for background CPU/temp polling",
    )
    args = ap.parse_args()

    node_hosts = []
    for spec in args.node_health:
        if "=" in spec:
            n, t = spec.split("=", 1)
            node_hosts.append((n, t))

    bridge = SchedulerBridge(
        args.daemon_bin,
        args.replica,
        args.tokenizer,
        pipeline_depth=args.pipeline_depth,
        prefill_chunk=args.prefill_chunk,
        max_batch_tokens=args.max_batch_tokens,
        max_active_slots=args.max_active_slots,
        max_queue=args.max_queue,
        policy=args.policy,
        model_id=args.model_id,
    )
    monitor = NodeHealthMonitor(node_hosts)
    monitor.start()

    class LargeBacklogHTTPServer(ThreadingHTTPServer):
        request_queue_size = 128
        allow_reuse_address = True

    server = LargeBacklogHTTPServer((args.host, args.port), make_handler(bridge, monitor))
    server.daemon_threads = True

    def handle_sig(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    sys.stderr.write(
        f"[multiseq-http] listening on http://{args.host}:{args.port} "
        f"model={args.model_id} replicas={len(args.replica)} "
        f"depth={args.pipeline_depth} slots={args.max_active_slots} "
        f"chunk={args.prefill_chunk} max_queue={args.max_queue}\n"
    )
    sys.stderr.flush()

    try:
        server.serve_forever()
    finally:
        server.server_close()
        monitor.stop()
        bridge.shutdown()
        sys.stderr.write("[multiseq-http] stopped cleanly\n")
        sys.stderr.flush()


if __name__ == "__main__":
    main()
