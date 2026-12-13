#!/usr/bin/env python3
"""32B TP-4 HTTP concurrency=4 benchmark with longer coding prompts (~400-520 prompt
tokens, max_tokens=128) and mixed long+short arrivals at max_pos=1024, slots=4.
Measures prefill contention, KV-cache/RSS pressure, tail latency (TTFT/TPOT/complete),
swap delta, thermals, throttling, and clean 4-rank shutdown."""

import http.client
import json
import signal
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from tokenizers import Tokenizer

from cpu7b_multiseq_bench_20261213 import HOSTS, PROMPTS, SSH, TOKENIZER_PATH, read_cpu_and_health
from cpu_tp4_humaneval_20261213 import MODEL_SPECS, SERVER_PY

HTTP_PORT = 18896
BASE_PORT = 21060
ALL_HOSTS = ["rpi5d", "rpi58", "rpi4-4", "rpi5b"]


def build_long_coding_prompts(tok: Tokenizer) -> list[tuple[str, str]]:
    """Build 4 distinct ~420-520 token realistic Python coding prompts."""
    specs = [
        ("rate_limiter",
         "Implement a thread-safe sliding-window rate limiter class `SlidingWindowLimiter` in Python.",
         "class RequestEvent:\n    def __init__(self, client_id: str, ts_ms: int, cost: int = 1):\n"
         "        self.client_id = client_id\n        self.ts_ms = ts_ms\n        self.cost = cost\n\n"
         "Requirements:\n"
         "1. Track per-client timestamps in a deque and evict events older than `window_ms`.\n"
         "2. Support weighted request costs (`cost >= 1`), burst allowance, and `retry_after_ms(client_id, now_ms)`.\n"
         "3. Guard state transitions with a per-bucket lock and expose `stats()` returning allowed/rejected counts.\n"
         "4. Handle out-of-order timestamps gracefully without negative sleep durations.\n"),
        ("ttl_lru",
         "Implement an O(1) LRU cache with per-entry TTL expiration `TTLLRUCache` in Python.",
         "from collections import OrderedDict\nimport time\n\n"
         "Requirements:\n"
         "1. Support `get(key, now=None)`, `put(key, value, ttl_s=None, now=None)`, `delete(key)`, and `purge_expired(now=None)`.\n"
         "2. Lazy expiration on `get` plus bounded capacity eviction of the least-recently-used live key on `put`.\n"
         "3. Track hit/miss/eviction/expiration counters in `metrics()`.\n"
         "4. Provide a `get_or_set(key, factory, ttl_s=None)` helper that avoids storing None if factory raises.\n"),
        ("jsonl_stream",
         "Implement a fault-tolerant streaming JSON-lines aggregator `TelemetryAggregator` in Python.",
         "import json\nfrom collections import defaultdict\n\n"
         "Input records have schema: {'host': str, 'ts_ms': int, 'latency_ms': float, 'status': int}.\n"
         "Requirements:\n"
         "1. Parse chunks split across arbitrary byte boundaries via `feed(chunk: str)`.\n"
         "2. Skip malformed JSON lines and negative latencies, counting each error type separately.\n"
         "3. Deduplicate by `(host, ts_ms)` keeping the latest record, and bucket into fixed `window_ms` windows.\n"
         "4. Emit per-(host, window) count, mean, p95 latency, and 5xx error rate in `flush()`.\n"),
        ("ring_metrics",
         "Implement a fixed-memory ring-buffer latency histogram `RingHistogram` in Python.",
         "import math\n\n"
         "Requirements:\n"
         "1. Maintain a fixed-size circular buffer of `capacity` float latency samples with O(1) `record(val)`.\n"
         "2. Reject NaN/Inf/negative samples with a counter instead of raising.\n"
         "3. Compute exact `quantile(q)` for `q in [0.0, 1.0]`, `mean()`, `min()`, `max()`, and `reset()`.\n"
         "4. Support merging two `RingHistogram` snapshots into a combined summary.\n"),
    ]
    filler = (
        "# Existing helper utilities in the repository:\n"
        "def clamp(val: float, lo: float, hi: float) -> float:\n"
        "    return lo if val < lo else (hi if val > hi else val)\n\n"
        "def format_ms(ms: float) -> str:\n"
        "    return f'{ms:.2f}ms' if ms < 1000.0 else f'{ms/1000.0:.2f}s'\n\n"
        "class HealthSnapshot:\n"
        "    def __init__(self, node: str, rss_mib: float, temp_c: float, ok: bool = True):\n"
        "        self.node = node\n        self.rss_mib = rss_mib\n        self.temp_c = temp_c\n        self.ok = ok\n"
        "    def to_dict(self) -> dict:\n"
        "        return {'node': self.node, 'rss_mib': self.rss_mib, 'temp_c': self.temp_c, 'ok': self.ok}\n\n"
    )
    out = []
    for name, title, body in specs:
        text = f"# Task: {title}\n\n{body}\n{filler}\n{filler}\n# Write clean, well-typed Python code below:\n```python\n"
        n_tok = len(tok.encode(text).ids)
        print(f"PROMPT[{name}] tokens={n_tok}", flush=True)
        out.append((name, text))
    return out


def http_json(method, path, payload=None, timeout=600):
    conn = http.client.HTTPConnection("127.0.0.1", HTTP_PORT, timeout=timeout)
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    body = json.dumps(payload) if payload is not None else None
    conn.request(method, path, body=body, headers=headers)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    conn.close()
    return resp.status, json.loads(raw) if raw.strip() else None


def http_stream(label: str, prompt_text: str, max_tokens: int, delay_s: float = 0.0, timeout: int = 1200):
    if delay_s > 0:
        time.sleep(delay_s)
    t0 = time.monotonic()
    conn = http.client.HTTPConnection("127.0.0.1", HTTP_PORT, timeout=timeout)
    payload = {
        "model": "qwen2.5-coder-32b-int4-tp4",
        "prompt": prompt_text,
        "max_tokens": max_tokens,
        "stream": True,
    }
    conn.request("POST", "/v1/completions", body=json.dumps(payload), headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    assert resp.status == 200, f"HTTP {resp.status} on {label}"
    chunks, saw_done = [], False
    while True:
        line = resp.readline()
        if not line:
            break
        s = line.decode("utf-8", errors="replace").strip()
        if not s.startswith("data: "):
            continue
        data = s[6:]
        if data == "[DONE]":
            saw_done = True
            break
        chunks.append(json.loads(data))
    resp.close()
    conn.close()
    assert saw_done, f"missing [DONE] on {label}"
    return {"label": label, "wall_ms": (time.monotonic() - t0) * 1000.0, "obs": chunks[-1].get("x_littlebit", {})}


def snapshot_health(tag: str, pre: dict):
    for h in ALL_HOSTS:
        st = read_cpu_and_health(h)
        rss = subprocess.run(
            SSH + [HOSTS[h]["ssh"], "pid=$(pgrep -f '[t]p-daemon' | head -n1); grep -E 'VmRSS|VmHWM' /proc/$pid/status 2>/dev/null | awk '{printf \"%s=%dMiB \", $1, $2/1024}'"],
            text=True, capture_output=True, check=True,
        ).stdout.strip()
        dswap = st["swap_kib"] - pre[h]["swap_kib"]
        print(
            f"HEALTH[{tag}] {h} {rss}avail_mib={st['avail_kib']//1024} "
            f"swap_kib={st['swap_kib']} (delta={dswap:+d}) temp_c={st['temp_c']} throttle={st['throttle']}",
            flush=True,
        )


def main():
    tok = Tokenizer.from_file(TOKENIZER_PATH)
    long_prompts = build_long_coding_prompts(tok)
    spec = MODEL_SPECS["32b"]
    pre = {h: read_cpu_and_health(h) for h in ALL_HOSTS}
    for h in ALL_HOSTS:
        st = pre[h]
        print(f"PRE_HEALTH {h} avail_mib={st['avail_kib']//1024} swap_kib={st['swap_kib']} temp_c={st['temp_c']} throttle={st['throttle']}", flush=True)

    cmd = [
        sys.executable, "-u", SERVER_PY,
        "--tokenizer", TOKENIZER_PATH,
        "--model-config", spec["model_config"],
        "--model-id", spec["model_id"],
        "--host", "127.0.0.1", "--port", str(HTTP_PORT),
        "--base-port", str(BASE_PORT),
        "--max-pos", "1024",
        "--max-slots", "4",
        "--prefill-chunk", "16",
        "--max-batch-tokens", "16",
        "--max-queue", "8",
        "--threads", "4",
    ]
    for rs in spec["rank_specs"]:
        cmd.extend(["--rank-spec", rs])

    srv = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 120.0
        while time.monotonic() < deadline:
            if srv.poll() is not None:
                _, err = srv.communicate(timeout=5)
                raise RuntimeError(f"server exited early ({srv.returncode}): {err}")
            try:
                code, body = http_json("GET", "/health", timeout=5)
                if code == 200 and body and body.get("status") == "ok":
                    print(f"SERVER_READY {body['config']}", flush=True)
                    break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("server did not become healthy")

        # Scenario 1: 4 simultaneous ~420-480 token coding prompts, max_tokens=128
        print("\n=== SCENARIO 1: 4 SIMULTANEOUS LONG CODING PROMPTS (max_tokens=128, slots=4, max_pos=1024) ===", flush=True)
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(http_stream, name, text, 128, 0.0, 1200) for name, text in long_prompts]
            res1 = [f.result(timeout=1200) for f in futs]
        w1 = time.monotonic() - t0
        tot1 = sum(len(r["obs"]["token_ids"]) for r in res1)
        ttfts1 = [r["obs"]["ttft_ms"] / 1000.0 for r in res1]
        tpots1 = [r["obs"]["tpot_ms"] for r in res1]
        comps1 = [r["obs"]["complete_ms"] / 1000.0 for r in res1]
        for r in res1:
            o = r["obs"]
            print(
                f"  req {r['label']:13s}: ptok={o.get('prompt_tokens',0):3d} gen={len(o['token_ids']):3d} "
                f"ttft={o['ttft_ms']/1000.0:6.1f}s tpot={o['tpot_ms']:6.1f}ms complete={o['complete_ms']/1000.0:6.1f}s",
                flush=True,
            )
        print(
            f"SCENARIO1_SUMMARY wall={w1:.2f}s tot_gen={tot1} agg_tok_s={tot1/w1:.3f} "
            f"ttft_mean={statistics.mean(ttfts1):.1f}s ttft_max={max(ttfts1):.1f}s "
            f"tpot_mean={statistics.mean(tpots1):.1f}ms tpot_max={max(tpots1):.1f}ms "
            f"comp_max={max(comps1):.1f}s",
            flush=True,
        )
        snapshot_health("SCEN1", pre)

        # Scenario 2: Mixed 2 long (~460 tok) at t=0 + 2 short (p0=34 tok, p1=38 tok) at t=+0.5s, max_tokens=64
        print("\n=== SCENARIO 2: MIXED 2 LONG (t=0) + 2 SHORT (t=+0.5s) (max_tokens=64, slots=4, max_pos=1024) ===", flush=True)
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(http_stream, "long_0", long_prompts[0][1], 64, 0.0, 1200),
                ex.submit(http_stream, "long_1", long_prompts[1][1], 64, 0.0, 1200),
                ex.submit(http_stream, "short_p0", PROMPTS["p0"], 64, 0.5, 1200),
                ex.submit(http_stream, "short_p1", PROMPTS["p1"], 64, 0.5, 1200),
            ]
            res2 = [f.result(timeout=1200) for f in futs]
        w2 = time.monotonic() - t0
        tot2 = sum(len(r["obs"]["token_ids"]) for r in res2)
        for r in res2:
            o = r["obs"]
            print(
                f"  req {r['label']:10s}: ptok={o.get('prompt_tokens',0):3d} gen={len(o['token_ids']):3d} "
                f"ttft={o['ttft_ms']/1000.0:6.1f}s tpot={o['tpot_ms']:6.1f}ms complete={o['complete_ms']/1000.0:6.1f}s",
                flush=True,
            )
        print(
            f"SCENARIO2_SUMMARY wall={w2:.2f}s tot_gen={tot2} agg_tok_s={tot2/w2:.3f}",
            flush=True,
        )
        snapshot_health("SCEN2", pre)
    finally:
        srv.send_signal(signal.SIGTERM)
        _, serr = srv.communicate(timeout=40)
        if srv.returncode != 0:
            print(f"SERVER_STDERR:\n{serr}", file=sys.stderr, flush=True)
        for h in ALL_HOSTS:
            out = subprocess.run(
                SSH + [HOSTS[h]["ssh"], "pgrep -af '[t]p-daemon' || echo CLEAN"],
                text=True, capture_output=True, check=True,
            ).stdout.strip()
            print(f"SHUTDOWN_CHECK {h} procs={out}", flush=True)
            assert out == "CLEAN", f"Leftover tp-daemon on {h}: {out}"

    print("\nALL 32B TP-4 LONG-PROMPT CONCURRENCY TESTS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
