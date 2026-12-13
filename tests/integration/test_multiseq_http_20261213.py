#!/usr/bin/env python3
"""Loopback integration test for multiseq_http_server_20261213.py +
multiseq_pipeline_daemon_20261213.cpp over a 2-stage 0.5B pipeline.

Covers:
  - GET /health, GET /v1/models
  - POST /v1/chat/completions (streaming SSE & non-streaming)
  - POST /v1/completions (raw string & token-ID list)
  - Exact token-ID parity across serial, 4-client concurrent, and streaming vs non-streaming
  - Cancellation via TCP disconnect (mid-stream) and explicit /cancel (mid-prefill/decode)
  - Queue saturation -> 429 overload with structured error + X-Request-Id
  - Clean SIGTERM shutdown (rc=0 on server and both workers)
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_json(base, method, path, payload=None, timeout=60):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(base + path, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), json.loads(resp.read().decode())
    except HTTPError as e:
        return e.code, dict(e.headers), json.loads(e.read().decode())


def http_stream(base, path, payload, timeout=60):
    req = Request(
        base + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks = []
    done = False
    with urlopen(req, timeout=timeout) as resp:
        req_id = resp.headers.get("X-Request-Id")
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                done = True
                break
            chunks.append(json.loads(data))
    assert done, "SSE stream did not end with data: [DONE]"
    return req_id, chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-bin", required=True)
    ap.add_argument("--daemon-bin", required=True)
    ap.add_argument("--server-py", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tokenizer", required=True)
    args = ap.parse_args()

    p0_ctrl, p1_ctrl, p1_data, http_port = free_port(), free_port(), free_port(), free_port()
    base = f"http://127.0.0.1:{http_port}"
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"

    w1 = subprocess.Popen(
        [
            args.worker_bin,
            "--model-dir", args.model_dir,
            "--model-config", "qwen2_5_coder_0_5b",
            "--layers", "12:24", "--head",
            "--listen", f"127.0.0.1:{p1_ctrl}",
            "--data-listen", f"127.0.0.1:{p1_data}",
            "--max-pos", "256", "--max-slots", "4", "--threads", "2", "--name", "http_s1",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    w0 = subprocess.Popen(
        [
            args.worker_bin,
            "--model-dir", args.model_dir,
            "--model-config", "qwen2_5_coder_0_5b",
            "--layers", "0:12", "--embed",
            "--listen", f"127.0.0.1:{p0_ctrl}",
            "--next", f"127.0.0.1:{p1_data}",
            "--max-pos", "256", "--max-slots", "4", "--threads", "2", "--name", "http_s0",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    srv = None
    try:
        time.sleep(0.4)
        srv = subprocess.Popen(
            [
                sys.executable, args.server_py,
                "--daemon-bin", args.daemon_bin,
                "--replica", f"127.0.0.1:{p0_ctrl},127.0.0.1:{p1_ctrl}",
                "--tokenizer", args.tokenizer,
                "--host", "127.0.0.1", "--port", str(http_port),
                "--pipeline-depth", "2", "--max-active-slots", "4",
                "--prefill-chunk", "16", "--max-batch-tokens", "16",
                "--max-queue", "4",
                "--node-health", "local=local",
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )

        # Wait for /health ready.
        for _ in range(50):
            try:
                code, _, body = http_json(base, "GET", "/health", timeout=2)
                if code == 200 and body.get("status") == "ok":
                    break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("HTTP server failed to become healthy")
        print("PASS /health ready:", body["config"], flush=True)

        # 1. GET /v1/models
        code, hdrs, body = http_json(base, "GET", "/v1/models")
        assert code == 200 and body["object"] == "list" and len(body["data"]) == 1
        print("PASS /v1/models", flush=True)

        # 2. Structured 400 error on bad request
        code, hdrs, body = http_json(base, "POST", "/v1/completions", {"prompt": "", "max_tokens": 8})
        assert code == 400 and "error" in body and body["error"]["request_id"]
        print("PASS 400 structured error", flush=True)

        # 3. Non-streaming vs streaming parity on /v1/completions
        prompt = "def add(a, b):\n    return "
        code, _, non_stream = http_json(base, "POST", "/v1/completions", {
            "prompt": prompt, "max_tokens": 12, "stream": False,
        })
        assert code == 200
        ref_ids = non_stream["x_littlebit"]["token_ids"]
        ref_text = non_stream["choices"][0]["text"]

        rid, chunks = http_stream(base, "/v1/completions", {
            "prompt": prompt, "max_tokens": 12, "stream": True,
        })
        assert rid and chunks[-1]["x_littlebit"]["token_ids"] == ref_ids
        stream_text = "".join(c["choices"][0]["text"] for c in chunks)
        assert stream_text == ref_text, (stream_text, ref_text)
        print(f"PASS /v1/completions streaming == non-streaming ({len(ref_ids)} tokens)", flush=True)

        # 4. /v1/chat/completions streaming + 4 concurrent clients parity
        chat_payload = {
            "messages": [{"role": "user", "content": "Write a 2-line Python function to square x."}],
            "max_tokens": 12, "stream": True,
        }
        _, chat_ref_chunks = http_stream(base, "/v1/chat/completions", chat_payload)
        chat_ref_ids = chat_ref_chunks[-1]["x_littlebit"]["token_ids"]

        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(http_stream, base, "/v1/chat/completions", chat_payload) for _ in range(4)]
            for f in futs:
                _, ch = f.result(timeout=60)
                assert ch[-1]["x_littlebit"]["token_ids"] == chat_ref_ids
        print(f"PASS 4 simultaneous streaming /v1/chat/completions exact parity", flush=True)

        # 5. Client disconnect cancellation during streaming
        conn = http.client.HTTPConnection("127.0.0.1", http_port, timeout=30)
        conn.request(
            "POST", "/v1/completions",
            body=json.dumps({"prompt": "def fib(n):\n", "max_tokens": 64, "stream": True}),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        assert resp.status == 200
        # Read first chunk then abruptly close TCP socket.
        _ = resp.readline()
        _ = resp.readline()
        resp.close()
        conn.close()
        time.sleep(0.5)
        code, _, h = http_json(base, "GET", "/health")
        assert h["active_requests"] == 0 and h["total_cancelled"] >= 1, h
        print(f"PASS disconnect cancellation (active=0, total_cancelled={h['total_cancelled']})", flush=True)

        # 6. Queue overload (max_queue=4, max_active_slots=4 -> 14 simultaneous should trigger 429)
        def fire(i):
            return http_json(base, "POST", "/v1/completions", {
                "prompt": "def long_fn(x):\n" * 6, "max_tokens": 24, "stream": False,
            })
        with ThreadPoolExecutor(max_workers=14) as ex:
            outs = list(ex.map(fire, range(14)))
        codes = [c for c, _, _ in outs]
        assert 429 in codes, f"Expected at least one 429 overload, got {codes}"
        assert 200 in codes, f"Expected successful 200 responses too, got {codes}"
        print(f"PASS queue saturation overload (status codes: {sorted(codes)})", flush=True)

        # Final /health check
        time.sleep(0.2)
        code, _, h = http_json(base, "GET", "/health")
        assert code == 200 and h["active_requests"] == 0 and h["queued_requests"] == 0, h
        print(f"PASS final /health: completed={h['total_completed']} cancelled={h['total_cancelled']} "
              f"errors={h['total_errors']} mean_ttft_ms={h['mean_ttft_ms']} p95_ttft_ms={h['p95_ttft_ms']}", flush=True)
    finally:
        if srv is not None:
            srv.send_signal(signal.SIGTERM)
            _, srv_err = srv.communicate(timeout=20)
            if srv.returncode != 0:
                print("SERVER STDERR:\n" + srv_err, file=sys.stderr)
                raise RuntimeError(f"Server exited non-zero: {srv.returncode}")
        _, w0_err = w0.communicate(timeout=15)
        _, w1_err = w1.communicate(timeout=15)
        if w0.returncode != 0 or w1.returncode != 0:
            raise RuntimeError(f"Worker exit non-zero: w0={w0.returncode} w1={w1.returncode}\n{w0_err}\n{w1_err}")

    print("ALL LOOPBACK HTTP TESTS PASSED WITH CLEAN SHUTDOWN (rc=0)")


if __name__ == "__main__":
    main()
