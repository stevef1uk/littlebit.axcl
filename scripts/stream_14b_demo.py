#!/usr/bin/env python3
"""Simple live streaming client for the 14B TP-4 HTTP server (port 18891)."""

import json
import sys
import time
from urllib.request import Request, urlopen

prompt = " ".join(sys.argv[1:]) or (
    "Write a short, vivid sci-fi story about four tiny computers working "
    "together to wake up a sleeping starship."
)
payload = {
    "model": "qwen2.5-coder-14b-int4-tp4",
    "stream": True,
    "max_tokens": 256,
    "messages": [{"role": "user", "content": prompt}],
}

t0 = time.monotonic()
first = None
toks = 0
req = Request(
    "http://127.0.0.1:18891/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urlopen(req, timeout=300) as resp:
    for raw in resp:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data: "):
            continue
        data = line[6:]
        if data == "[DONE]":
            break
        obj = json.loads(data)
        delta = obj["choices"][0]["delta"].get("content", "")
        if delta:
            if first is None:
                first = time.monotonic()
            toks += 1
            print(delta, end="", flush=True)
        if "x_littlebit" in obj:
            obs = obj["x_littlebit"]
            print(
                f"\n\n--- [14B TP-4] {obs.get('completion_tokens', toks)} tokens | "
                f"TTFT {obs.get('ttft_ms', 0)/1000:.2f}s | "
                f"TPOT {obs.get('tpot_ms', 0):.0f}ms "
                f"({1000.0/obs['tpot_ms']:.2f} tok/s decode) | "
                f"total {obs.get('complete_ms', 0)/1000:.2f}s ---"
            )
