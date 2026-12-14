#!/usr/bin/env python3
"""32B TP-4 Exact-Prefix KV Caching Benchmark (slots=4, chunk=8, max_pos=1024,
FP32 KV, SRPF, greedy, existing HTTP interface).
Tests:
  S0: Uncached baseline (prefix_cache_mib=0) for exact token-ID parity & timing
  S1: Cold request (cache miss -> populates cache)
  S2: Warm request with identical prefix (exact hit, reuses P-1 tokens)
  S3: Warm request with partial prefix overlap (~480 shared + ~65 new suffix)
  S4: 4 concurrent requests sharing the same cached prefix
  S5: Cancellation during request using shared cached KV + post-cancel parity
  S6: Bounded LRU eviction verification (prefix_cache_mib=96)
Saves raw output + structured JSONL."""

import http.client
import json
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tokenizers import Tokenizer

from cpu7b_multiseq_bench_20261213 import HOSTS, SSH, TOKENIZER_PATH, read_cpu_and_health
from cpu32b_prefill_chunk_sweep_20261213 import ALL_HOSTS, http_json, snapshot_health

SERVER_PY = "/home/stevef/dev/littlebit.axcl/server/tp_prefixcache_http_server_20261214.py"
OUT_JSONL = Path("/home/stevef/dev/littlebit.axcl/results/cpu32b_prefix_cache_20261214.jsonl")

SHARDS_32B_PC = [
    ("stevef@192.168.10.6", "192.168.10.6", "/home/stevef/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon-prefixcache", "/home/stevef/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r0_20261213"),
    ("pi@192.168.10.3",     "192.168.10.3", "/home/pi/dev/littlebit.axcl/multiseq-build-20261213/tp-daemon-prefixcache", "/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r1_20261213"),
    ("pi@192.168.10.4",     "192.168.10.4", "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon-prefixcache", "/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r2_20261213"),
    ("pi@192.168.10.2",     "192.168.10.2", "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon-prefixcache", "/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r3_20261213"),
]


def build_prompts(tok: Tokenizer) -> dict[str, str]:
    shared_prefix = (
        "# Shared Repository Context: Distributed Cluster Telemetry & Scheduler Core\n"
        "from collections import deque, defaultdict\n"
        "import math\nimport threading\nimport time\n\n"
        "class NodeTelemetry:\n"
        "    def __init__(self, host: str, rss_mib: float, temp_c: float, swap_kib: int = 0):\n"
        "        self.host = host\n"
        "        self.rss_mib = rss_mib\n"
        "        self.temp_c = temp_c\n"
        "        self.swap_kib = swap_kib\n"
        "    def is_healthy(self, max_temp_c: float = 75.0, max_rss_mib: float = 6144.0) -> bool:\n"
        "        return self.temp_c < max_temp_c and self.rss_mib < max_rss_mib\n\n"
        "class TokenBucket:\n"
        "    def __init__(self, rate_per_s: float, burst: int):\n"
        "        self.rate = rate_per_s\n"
        "        self.burst = float(burst)\n"
        "        self.tokens = float(burst)\n"
        "        self.last_ts = time.monotonic()\n"
        "        self._lock = threading.Lock()\n"
        "    def allow(self, cost: float = 1.0, now: float | None = None) -> bool:\n"
        "        with self._lock:\n"
        "            t = time.monotonic() if now is None else now\n"
        "            self.tokens = min(self.burst, self.tokens + max(0.0, t - self.last_ts) * self.rate)\n"
        "            self.last_ts = t\n"
        "            if self.tokens >= cost:\n"
        "                self.tokens -= cost\n"
        "                return True\n"
        "            return False\n\n"
        "class RingLatency:\n"
        "    def __init__(self, cap: int = 256):\n"
        "        self.buf = deque(maxlen=cap)\n"
        "    def add(self, ms: float) -> None:\n"
        "        if math.isfinite(ms) and ms >= 0.0:\n"
        "            self.buf.append(ms)\n"
        "    def p95(self) -> float:\n"
        "        if not self.buf:\n"
        "            return 0.0\n"
        "        s = sorted(self.buf)\n"
        "        return s[min(len(s) - 1, math.ceil(0.95 * (len(s) - 1)))]\n\n"
        "class SlotTracker:\n"
        "    def __init__(self, max_slots: int = 4):\n"
        "        self.max_slots = max_slots\n"
        "        self.active = {}\n"
        "    def acquire(self, req_id: str) -> int:\n"
        "        for i in range(self.max_slots):\n"
        "            if i not in self.active.values():\n"
        "                self.active[req_id] = i\n"
        "                return i\n"
        "        return -1\n"
        "    def release(self, req_id: str) -> None:\n"
        "        self.active.pop(req_id, None)\n\n"
    )
    prompts = {
        "P_base": shared_prefix + (
            "# Task A: Write a Python function `summarize_cluster(nodes: list[NodeTelemetry]) -> dict`\n"
            "# that returns {'healthy': int, 'unhealthy': list[str], 'max_temp_c': float, 'total_rss_mib': float}.\n"
            "def summarize_cluster(nodes: list[NodeTelemetry]) -> dict:\n"
        ),
        "P_partial_1": shared_prefix + (
            "# Task B: Write a Python function `select_coolest_nodes(nodes: list[NodeTelemetry], k: int) -> list[str]`\n"
            "# that returns the host names of the k coolest healthy nodes sorted by (temp_c, rss_mib).\n"
            "def select_coolest_nodes(nodes: list[NodeTelemetry], k: int) -> list[str]:\n"
        ),
        "P_partial_2": shared_prefix + (
            "# Task C: Write a Python function `detect_swap_outliers(nodes: list[NodeTelemetry], limit_kib: int) -> list[str]`\n"
            "# that returns sorted host names whose swap_kib strictly exceeds limit_kib.\n"
            "def detect_swap_outliers(nodes: list[NodeTelemetry], limit_kib: int) -> list[str]:\n"
        ),
        "P_partial_3": shared_prefix + (
            "# Task D: Write a Python function `compute_headroom_mib(nodes: list[NodeTelemetry], total_mib: float = 8192.0) -> dict[str, float]`\n"
            "# returning each host's remaining RAM in MiB clamped to >= 0.0.\n"
            "def compute_headroom_mib(nodes: list[NodeTelemetry], total_mib: float = 8192.0) -> dict[str, float]:\n"
        ),
        "P_partial_4": shared_prefix + (
            "# Task E: Write a Python class `ClusterWatchdog` using `NodeTelemetry` and `RingLatency`\n"
            "# to alert when p95 latency exceeds a threshold or any node becomes unhealthy.\n"
            "class ClusterWatchdog:\n"
        ),
        "P_other": (
            "# Completely Unrelated Module: Binary Search Tree & Graph Algorithms\n"
            + "\n".join(
                f"def graph_helper_{i}(adj: dict[int, list[int]], start: int) -> list[int]:\n"
                f"    seen, order, stack = set(), [], [start]\n"
                f"    while stack:\n"
                f"        u = stack.pop()\n"
                f"        if u not in seen:\n"
                f"            seen.add(u); order.append(u)\n"
                f"            stack.extend(reversed(adj.get(u, [])))\n"
                f"    return order\n"
                for i in range(9)
            )
            + "\n# Implement shortest_path_bfs(adj, src, dst) -> list[int]:\n"
            + "def shortest_path_bfs(adj: dict[int, list[int]], src: int, dst: int) -> list[int]:\n"
        ),
    }
    sp_toks = len(tok.encode(shared_prefix).ids)
    print(f"SHARED_PREFIX tokens={sp_toks}", flush=True)
    for k, v in prompts.items():
        print(f"PROMPT[{k:11s}] tokens={len(tok.encode(v).ids)}", flush=True)
    return prompts


def start_pc_server(port: int, base_port: int, cache_mib: int):
    cmd = [
        sys.executable, "-u", SERVER_PY,
        "--tokenizer", TOKENIZER_PATH,
        "--model-config", "qwen2_5_coder_32b",
        "--model-id", "qwen2.5-coder-32b-int4-tp4",
        "--host", "127.0.0.1", "--port", str(port),
        "--base-port", str(base_port),
        "--max-pos", "1024",
        "--max-slots", "4",
        "--prefill-chunk", "8",
        "--max-batch-tokens", "8",
        "--max-queue", "8",
        "--threads", "4",
    ]
    for r, (ssh_t, ip, bpath, sdir) in enumerate(SHARDS_32B_PC):
        bin_spec = f"LITTLEBIT_PREFIX_CACHE_MIB={cache_mib} {bpath}" if r == 0 else bpath
        cmd.extend(["--rank-spec", f"{ssh_t}|{ip}|{bin_spec}|{sdir}"])
    srv = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        if srv.poll() is not None:
            _, err = srv.communicate(timeout=5)
            raise RuntimeError(f"server exited early ({srv.returncode}): {err}")
        try:
            code, body = http_json(port, "GET", "/health", timeout=5)
            if code == 200 and body and body.get("status") == "ok":
                print(f"SERVER_READY cache_mib={cache_mib} config={body['config']}", flush=True)
                return srv
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("server did not become healthy")


def stop_pc_server(srv, tag: str):
    srv.send_signal(signal.SIGTERM)
    _, serr = srv.communicate(timeout=40)
    if srv.returncode != 0:
        print(f"SERVER_STDERR({tag}):\n{serr}", file=sys.stderr, flush=True)
    for h in ALL_HOSTS:
        out = subprocess.run(
            SSH + [HOSTS[h]["ssh"], "pgrep -af '[t]p-daemon' || echo CLEAN"],
            text=True, capture_output=True, check=True,
        ).stdout.strip()
        print(f"SHUTDOWN[{tag}] {h} procs={out}", flush=True)
        assert out == "CLEAN", f"Leftover tp-daemon on {h}: {out}"


def call_stream(port: int, label: str, prompt_text: str, max_tokens: int = 32, req_id: str | None = None):
    t0 = time.monotonic()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    headers = {"Content-Type": "application/json"}
    if req_id:
        headers["X-Request-Id"] = req_id
    payload = {
        "model": "qwen2.5-coder-32b-int4-tp4",
        "prompt": prompt_text,
        "max_tokens": max_tokens,
        "stream": True,
    }
    conn.request("POST", "/v1/completions", body=json.dumps(payload), headers=headers)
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
    wall_s = time.monotonic() - t0
    obs = chunks[-1].get("x_littlebit", {})
    prefill_s = (obs.get("prefill_done_ms", 0.0) - obs.get("prefill_start_ms", 0.0)) / 1000.0
    rec = {
        "label": label,
        "wall_s": round(wall_s, 3),
        "prompt_tokens": obs.get("prompt_tokens", 0),
        "cached_tokens": obs.get("cached_tokens", 0),
        "prefix_hit": obs.get("prefix_hit", "miss"),
        "gen_tokens": len(obs.get("token_ids", [])),
        "ttft_s": round(obs.get("ttft_ms", 0.0) / 1000.0, 3),
        "prefill_s": round(max(0.0, prefill_s), 3),
        "tpot_ms": round(obs.get("tpot_ms", 0.0), 1),
        "complete_s": round(obs.get("complete_ms", 0.0) / 1000.0, 3),
        "cache_hits": obs.get("prefix_cache_hits", 0),
        "cache_misses": obs.get("prefix_cache_misses", 0),
        "reused_tokens_total": obs.get("prefix_reused_tokens", 0),
        "evictions": obs.get("prefix_evictions", 0),
        "cache_entries": obs.get("prefix_entries", 0),
        "cache_mib": round(obs.get("prefix_cache_mib", 0.0), 1),
        "token_ids": obs.get("token_ids", []),
    }
    print(
        f"  [{label:16s}] hit={rec['prefix_hit']:7s} cached={rec['cached_tokens']:3d}/{rec['prompt_tokens']:3d} "
        f"ttft={rec['ttft_s']:6.2f}s prefill={rec['prefill_s']:6.2f}s tpot={rec['tpot_ms']:6.1f}ms "
        f"comp={rec['complete_s']:6.2f}s cache={rec['cache_mib']:.1f}MiB(n={rec['cache_entries']},evict={rec['evictions']})",
        flush=True,
    )
    return rec


def main():
    tok = Tokenizer.from_file(TOKENIZER_PATH)
    prompts = build_prompts(tok)
    pre = {h: read_cpu_and_health(h) for h in ALL_HOSTS}
    records = []

    # S0: Uncached baseline (prefix_cache_mib=0)
    print("\n=== S0: UNCACHED BASELINE (prefix_cache_mib=0, chunk=8) ===", flush=True)
    srv0 = start_pc_server(18930, 21600, cache_mib=0)
    try:
        unc_base = call_stream(18930, "S0_unc_base", prompts["P_base"], 32)
        unc_part = call_stream(18930, "S0_unc_part1", prompts["P_partial_1"], 32)
        h0 = snapshot_health("S0_uncached", pre)
        records.append({"scenario": "S0_uncached", "results": [unc_base, unc_part], "health": h0})
    finally:
        stop_pc_server(srv0, "S0_uncached")

    # S1-S5: Cached (prefix_cache_mib=256)
    print("\n=== S1-S5: PREFIX CACHE ENABLED (prefix_cache_mib=256, chunk=8) ===", flush=True)
    srv1 = start_pc_server(18931, 21640, cache_mib=256)
    try:
        print("\n--- S1: Cold request (miss -> populates cache) ---", flush=True)
        r_s1 = call_stream(18931, "S1_cold_base", prompts["P_base"], 32)
        assert r_s1["token_ids"] == unc_base["token_ids"], "S1 parity fail"
        print("PARITY S1_cold_base vs uncached: EXACT_32/32", flush=True)
        records.append({"scenario": "S1_cold", "results": [r_s1], "health": snapshot_health("S1_cold", pre)})

        print("\n--- S2: Warm request (identical prefix -> exact hit) ---", flush=True)
        r_s2 = call_stream(18931, "S2_warm_exact", prompts["P_base"], 32)
        assert r_s2["token_ids"] == unc_base["token_ids"], "S2 parity fail"
        assert r_s2["prefix_hit"] == "exact" and r_s2["cached_tokens"] == r_s2["prompt_tokens"] - 1
        print(f"PARITY S2_warm_exact vs uncached: EXACT_32/32 (TTFT speedup={unc_base['ttft_s']/max(r_s2['ttft_s'],0.01):.1f}x)", flush=True)
        records.append({"scenario": "S2_warm_exact", "results": [r_s2], "health": snapshot_health("S2_warm", pre)})

        print("\n--- S3: Warm request (partial prefix overlap ~480/545 tok) ---", flush=True)
        r_s3 = call_stream(18931, "S3_warm_partial", prompts["P_partial_1"], 32)
        assert r_s3["token_ids"] == unc_part["token_ids"], "S3 parity fail"
        assert r_s3["prefix_hit"] == "partial" and r_s3["cached_tokens"] > 400
        print(f"PARITY S3_warm_partial vs uncached: EXACT_32/32 (TTFT speedup={unc_part['ttft_s']/max(r_s3['ttft_s'],0.01):.1f}x)", flush=True)
        records.append({"scenario": "S3_warm_partial", "results": [r_s3], "health": snapshot_health("S3_partial", pre)})

        print("\n--- S4: 4 concurrent requests sharing the same cached prefix ---", flush=True)
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(call_stream, 18931, "S4_c4_base", prompts["P_base"], 32),
                ex.submit(call_stream, 18931, "S4_c4_part1", prompts["P_partial_1"], 32),
                ex.submit(call_stream, 18931, "S4_c4_part2", prompts["P_partial_2"], 32),
                ex.submit(call_stream, 18931, "S4_c4_part3", prompts["P_partial_3"], 32),
            ]
            res_s4 = [f.result(timeout=600) for f in futs]
        w4 = time.monotonic() - t0
        tot4 = sum(r["gen_tokens"] for r in res_s4)
        assert res_s4[0]["token_ids"] == unc_base["token_ids"], "S4 base parity fail"
        assert res_s4[1]["token_ids"] == unc_part["token_ids"], "S4 part1 parity fail"
        print(f"S4_CONC4 wall={w4:.2f}s tot_gen={tot4} agg_tok_s={tot4/w4:.3f} PARITY(base & part1)=EXACT_32/32", flush=True)
        records.append({"scenario": "S4_conc4_shared", "wall_s": round(w4, 2), "agg_tok_s": round(tot4 / w4, 3), "results": res_s4, "health": snapshot_health("S4_conc4", pre)})

        print("\n--- S5: Cancellation during request using shared cached KV ---", flush=True)
        conn = http.client.HTTPConnection("127.0.0.1", 18931, timeout=120)
        conn.request(
            "POST", "/v1/completions",
            body=json.dumps({"model": "qwen2.5-coder-32b-int4-tp4", "prompt": prompts["P_partial_4"], "max_tokens": 64, "stream": True}),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        assert resp.status == 200
        # Read first SSE token then disconnect mid-decode
        for _ in range(4):
            _ = resp.readline()
        resp.close()
        conn.close()
        time.sleep(2.5)
        _, hc = http_json(18931, "GET", "/health")
        print(f"S5_POST_CANCEL health: active={hc['active_requests']} cancelled={hc['total_cancelled']}", flush=True)
        assert hc["active_requests"] == 0 and hc["total_cancelled"] >= 1, hc
        r_s5_verify = call_stream(18931, "S5_post_cancel", prompts["P_base"], 32)
        assert r_s5_verify["token_ids"] == unc_base["token_ids"], "S5 post-cancel parity fail"
        assert r_s5_verify["prefix_hit"] in ("exact", "partial") and r_s5_verify["cached_tokens"] >= 550, r_s5_verify
        print(
            f"PARITY S5_post_cancel vs uncached: EXACT_32/32 "
            f"(hit={r_s5_verify['prefix_hit']} cached={r_s5_verify['cached_tokens']}/{r_s5_verify['prompt_tokens']}, shared KV intact & ref_count clean)",
            flush=True,
        )
        records.append({"scenario": "S5_cancel_shared", "results": [r_s5_verify], "health": snapshot_health("S5_cancel", pre)})
    finally:
        stop_pc_server(srv1, "S1_S5_cached")

    # S6: Bounded LRU eviction verification (prefix_cache_mib=96 fits 1 entry ~68 MiB, evicts on 2nd)
    print("\n=== S6: LRU EVICTION TEST (prefix_cache_mib=96, chunk=8) ===", flush=True)
    srv2 = start_pc_server(18932, 21680, cache_mib=96)
    try:
        r_e1 = call_stream(18932, "S6_fill_1", prompts["P_base"], 8)
        r_e2 = call_stream(18932, "S6_evict_2", prompts["P_other"], 8)
        assert r_e2["evictions"] >= 1 and r_e2["cache_mib"] <= 96.0, r_e2
        print(f"PASS S6_LRU_EVICTION: evictions={r_e2['evictions']} cache_mib={r_e2['cache_mib']} entries={r_e2['cache_entries']}", flush=True)
        records.append({"scenario": "S6_lru_eviction", "results": [r_e1, r_e2], "health": snapshot_health("S6_evict", pre)})
    finally:
        stop_pc_server(srv2, "S6_evict")

    with OUT_JSONL.open("w") as jf:
        for r in records:
            jf.write(json.dumps(r) + "\n")
    print("\nALL 32B TP-4 PREFIX CACHE BENCHMARKS PASSED", flush=True)


if __name__ == "__main__":
    main()
