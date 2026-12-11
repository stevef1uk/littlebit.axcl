#!/usr/bin/env python3
"""End-to-end HTTP test for server/cpu_server.py over littlebit-cpu."""

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request


def fail(msg):
    sys.stderr.write("FAIL: " + msg + "\n")
    sys.exit(1)


def request(url, payload=None, timeout=120):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8")


def wait_health(base, proc, deadline=60.0):
    start = time.monotonic()
    while time.monotonic() - start < deadline:
        if proc.poll() is not None:
            fail(f"server exited early (rc={proc.returncode})")
        try:
            status, body = request(base + "/health", timeout=2)
            if status == 200:
                return json.loads(body)
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(0.25)
    fail("server did not become healthy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-script", required=True)
    ap.add_argument("--worker", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    base = f"http://127.0.0.1:{args.port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            args.server_script,
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--worker",
            args.worker,
            "--model-dir",
            args.model_dir,
            "--tokenizer",
            args.tokenizer,
            "--threads",
            str(args.threads),
            "--max-pos",
            "512",
        ],
        stderr=sys.stderr,
    )
    try:
        meta = wait_health(base, proc)
        if "kernel" not in meta.get("worker", {}):
            fail(f"/health missing worker kernel: {meta}")

        status, body = request(base + "/v1/models")
        if status != 200 or not json.loads(body)["data"]:
            fail(f"/v1/models failed: {status} {body}")

        payload = {
            "messages": [{"role": "user", "content": "Say hello in one word."}],
            "max_tokens": 8,
            "stream": False,
        }
        status, body = request(base + "/v1/chat/completions", payload)
        if status != 200:
            fail(f"chat failed: {status} {body}")
        obj = json.loads(body)
        choice = obj["choices"][0]
        if not isinstance(choice["message"].get("content"), str):
            fail(f"missing assistant content: {obj}")
        if obj["usage"]["prompt_tokens"] < 1 or obj["usage"]["completion_tokens"] < 1:
            fail(f"bad usage: {obj['usage']}")
        if "decode_tok_s" not in obj.get("performance", {}):
            fail("missing performance stats")

        status, body = request(
            base + "/v1/chat/completions",
            {"prompt": "def add(a, b):", "max_tokens": 4, "stream": False},
        )
        if status != 200:
            fail(f"prompt chat failed: {status} {body}")

        status, body = request(
            base + "/v1/chat/completions",
            {"prompt": "hi", "max_tokens": 0, "stream": False},
            timeout=10,
        )
        if status != 400:
            fail(f"invalid max_tokens not rejected: {status} {body}")

        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps(
                {
                    "messages": [{"role": "user", "content": "Count to three."}],
                    "max_tokens": 8,
                    "stream": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        events = []
        with urllib.request.urlopen(req, timeout=120) as resp:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if line.startswith("data: "):
                    events.append(line[6:])
        if "[DONE]" not in events:
            fail("stream missing [DONE]")
        if not any(ev != "[DONE]" for ev in events):
            fail("stream produced no chunks")

        request(base + "/shutdown", {}, timeout=30)
        rc = proc.wait(timeout=30)
        if rc != 0:
            fail(f"server exit code {rc}")
        print(f"http api OK model={obj['model']} kernel={meta['worker']['kernel']}")
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)


if __name__ == "__main__":
    main()
