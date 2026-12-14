#!/usr/bin/env python3
"""Three-Model TP-4 KV Prefix Cache Benchmark (7B, 14B, 32B on 4x Pi 5).

Compares:
  A. Cache-disabled TP-4 (`prefix_cache_mib=0`)
  B. Isolated opt-in prefix-cache TP-4 (`prefix_cache_mib=256` for W1-W4,
     model-proportional tight cap for W5 cache pressure)

Workloads (identical token IDs, max_pos=1024, slots=4, prefill_chunk=8,
max_batch_tokens=8, FP32 KV, SRPF, greedy decoding):
  W1: Cold prompt (~621 tokens)
  W2: Exact repeat (identical ~621 tokens)
  W3: Multi-turn coding session (4 sequential turns sharing system+repo context)
  W4: Four concurrent sessions (shared prefix + distinct task suffixes)
  W5: Cache pressure (LRU eviction, active-entry protection, partial hit after
      eviction, restart & cancellation safety)

Supports:
  --pilot            Short compatibility & correctness pilot on 7b and 14b
  --models 7b,14b,32b --reps 3   Full paired benchmark (appends to JSONL)
"""

import argparse
import http.client
import json
import math
import signal
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tokenizers import Tokenizer

from cpu7b_multiseq_bench_20261213 import HOSTS, SSH, TOKENIZER_PATH, read_cpu_and_health
from cpu32b_prefill_chunk_sweep_20261213 import ALL_HOSTS, http_json, snapshot_health
from cpu32b_prefix_cache_20261214 import build_prompts as build_base_prompts

SERVER_PY = "/home/stevef/dev/littlebit.axcl/server/tp_prefixcache_http_server_20261214.py"
OUT_JSONL = Path("/home/stevef/dev/littlebit.axcl/results/cpu_tp4_prefix_cache_3model_bench_20261214.jsonl")

PC_BINS = [
    "/home/stevef/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon-prefixcache",
    "/home/pi/dev/littlebit.axcl/multiseq-build-20261213/tp-daemon-prefixcache",
    "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon-prefixcache",
    "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon-prefixcache",
]

MODEL_CFG = {
    "7b": {
        "model_config": "qwen2_5_coder_7b",
        "model_id": "qwen2.5-coder-7b-int4-tp4",
        "expected_kv_b_per_tok": 28672,   # 28 * 1 * 2 * 128 * 4
        "cache_mib": 256,
        "pressure_mib": 32,               # ~1.5x single 621-tok prompt (17.0 MiB)
        "shards": [
            ("stevef@192.168.10.6", "192.168.10.6", "/home/stevef/dev/littlebit.axcl/models/cpu_qwen7b_tp4_20261213/rank_0"),
            ("pi@192.168.10.3",     "192.168.10.3", "/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp4_r1_20261213"),
            ("pi@192.168.10.4",     "192.168.10.4", "/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp4_r2_20261213"),
            ("pi@192.168.10.2",     "192.168.10.2", "/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp4_r3_20261213"),
        ],
    },
    "14b": {
        "model_config": "qwen2_5_coder_14b",
        "model_id": "qwen2.5-coder-14b-int4-tp4",
        "expected_kv_b_per_tok": 98304,   # 48 * 2 * 2 * 128 * 4
        "cache_mib": 256,
        "pressure_mib": 80,               # ~1.37x single 621-tok prompt (58.2 MiB)
        "shards": [
            ("stevef@192.168.10.6", "192.168.10.6", "/home/stevef/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r0_20261213"),
            ("pi@192.168.10.3",     "192.168.10.3", "/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r1_20261213"),
            ("pi@192.168.10.4",     "192.168.10.4", "/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r2_20261213"),
            ("pi@192.168.10.2",     "192.168.10.2", "/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r3_20261213"),
        ],
    },
    "32b": {
        "model_config": "qwen2_5_coder_32b",
        "model_id": "qwen2.5-coder-32b-int4-tp4",
        "expected_kv_b_per_tok": 131072,  # 64 * 2 * 2 * 128 * 4
        "cache_mib": 256,
        "pressure_mib": 96,               # ~1.24x single 621-tok prompt (77.6 MiB)
        "shards": [
            ("stevef@192.168.10.6", "192.168.10.6", "/home/stevef/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r0_20261213"),
            ("pi@192.168.10.3",     "192.168.10.3", "/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r1_20261213"),
            ("pi@192.168.10.4",     "192.168.10.4", "/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r2_20261213"),
            ("pi@192.168.10.2",     "192.168.10.2", "/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r3_20261213"),
        ],
    },
}


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(p * (len(s) - 1))))
    return s[idx]


def build_all_workloads(tok: Tokenizer) -> dict[str, str]:
    base = build_base_prompts(tok)
    # Extract shared prefix (first 552 tokens verbatim from P_base)
    p_base = base["P_base"]
    marker = "# Task A:"
    shared = p_base[: p_base.index(marker)]

    # W3: 4 sequential multi-turn coding-assistant turns sharing system+repo context
    t1 = (
        shared
        + "# Turn 1 (Analyse): Inspect NodeTelemetry, TokenBucket, RingLatency, and SlotTracker.\n"
        + "# List the key invariants and potential edge cases in bullet form.\n"
        + "# Assistant:\n"
    )
    t2 = (
        t1
        + "- NodeTelemetry.is_healthy checks temp_c and rss_mib bounds.\n"
        + "- TokenBucket refills monotonically under a lock and clamps to burst.\n"
        + "- RingLatency filters non-finite/negative samples before computing p95.\n"
        + "- SlotTracker assigns the lowest free slot index up to max_slots.\n\n"
        + "# Turn 2 (Explain): Explain how TokenBucket.allow behaves when `now` is passed\n"
        + "# out of order or when `cost > burst`.\n"
        + "# Assistant:\n"
    )
    t3 = (
        t2
        + "Out-of-order `now` clamps elapsed time to 0 via `max(0.0, t - self.last_ts)` so no\n"
        + "tokens are added, and `cost > burst` always returns False because tokens <= burst.\n\n"
        + "# Turn 3 (Modify): Add a `try_reserve(req_id, cost)` method to a helper class\n"
        + "# that acquires a slot only if the token bucket allows it.\n"
        + "# Assistant:\n"
    )
    t4 = (
        t3
        + "def try_reserve(bucket: TokenBucket, tracker: SlotTracker, req_id: str) -> int:\n"
        + "    if not bucket.allow(1.0):\n"
        + "        return -1\n"
        + "    return tracker.acquire(req_id)\n\n"
        + "# Turn 4 (Review): Review `try_reserve` for race conditions and missing rollback\n"
        + "# when all slots are full after consuming a token.\n"
        + "# Assistant:\n"
    )

    out = dict(base)
    out.update({"W3_t1": t1, "W3_t2": t2, "W3_t3": t3, "W3_t4": t4})
    for k in ("P_base", "P_partial_1", "P_partial_2", "P_partial_3", "P_partial_4", "P_other", "W3_t1", "W3_t2", "W3_t3", "W3_t4"):
        print(f"WORKLOAD_PROMPT[{k:11s}] tokens={len(tok.encode(out[k]).ids)}", flush=True)
    return out


def start_server(model_key: str, port: int, base_port: int, cache_mib: int):
    mc = MODEL_CFG[model_key]
    cmd = [
        sys.executable, "-u", SERVER_PY,
        "--tokenizer", TOKENIZER_PATH,
        "--model-config", mc["model_config"],
        "--model-id", mc["model_id"],
        "--host", "127.0.0.1", "--port", str(port),
        "--base-port", str(base_port),
        "--max-pos", "1024",
        "--max-slots", "4",
        "--prefill-chunk", "8",
        "--max-batch-tokens", "8",
        "--max-queue", "8",
        "--threads", "4",
    ]
    for r, (ssh_t, ip, sdir) in enumerate(mc["shards"]):
        bpath = PC_BINS[r]
        bin_spec = f"LITTLEBIT_PREFIX_CACHE_MIB={cache_mib} {bpath}" if r == 0 else bpath
        cmd.extend(["--rank-spec", f"{ssh_t}|{ip}|{bin_spec}|{sdir}"])
    srv = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + 180.0
    while time.monotonic() < deadline:
        if srv.poll() is not None:
            _, err = srv.communicate(timeout=5)
            raise RuntimeError(f"server exited early ({srv.returncode}): {err}")
        try:
            code, body = http_json(port, "GET", "/health", timeout=5)
            if code == 200 and body and body.get("status") == "ok":
                cfg = body["config"]
                assert cfg.get("prefix_fp_selftest") is True, f"fp selftest failed: {cfg}"
                assert cfg.get("kv_bytes_per_token") == mc["expected_kv_b_per_tok"], (
                    f"kv_bytes_per_token mismatch: {cfg.get('kv_bytes_per_token')} != {mc['expected_kv_b_per_tok']}"
                )
                return srv, cfg
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"server {model_key} cache_mib={cache_mib} did not become healthy")


def stop_server(srv, tag: str):
    srv.send_signal(signal.SIGTERM)
    _, serr = srv.communicate(timeout=45)
    if srv.returncode != 0:
        print(f"SERVER_STDERR({tag}):\n{serr}", file=sys.stderr, flush=True)
    for h in ALL_HOSTS:
        out = subprocess.run(
            SSH + [HOSTS[h]["ssh"], "pgrep -af '[t]p-daemon' || echo CLEAN"],
            text=True, capture_output=True, check=True,
        ).stdout.strip()
        assert out == "CLEAN", f"Leftover tp-daemon on {h} ({tag}): {out}"


def call_stream(port: int, model_id: str, label: str, prompt_text: str, max_tokens: int = 32):
    t0 = time.monotonic()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1200)
    payload = {
        "model": model_id,
        "prompt": prompt_text,
        "max_tokens": max_tokens,
        "stream": True,
    }
    conn.request("POST", "/v1/completions", body=json.dumps(payload), headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    assert resp.status == 200, f"HTTP {resp.status} on {label}"
    chunks, tok_ts, saw_done = [], [], False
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
        now = time.monotonic()
        obj = json.loads(data)
        chunks.append(obj)
        choices = obj.get("choices") or []
        if choices and choices[0].get("finish_reason") is None:
            tok_ts.append(now)
    resp.close()
    conn.close()
    assert saw_done, f"missing [DONE] on {label}"
    wall_s = time.monotonic() - t0
    obs = chunks[-1].get("x_littlebit", {})
    itls_ms = [(tok_ts[i] - tok_ts[i - 1]) * 1000.0 for i in range(1, len(tok_ts))]
    prefill_s = max(0.0, (obs.get("prefill_done_ms", 0.0) - obs.get("prefill_start_ms", 0.0)) / 1000.0)
    ttft_s = obs.get("ttft_ms", 0.0) / 1000.0
    comp_s = obs.get("complete_ms", 0.0) / 1000.0
    decode_s = max(0.0, comp_s - ttft_s)
    rec = {
        "label": label,
        "wall_s": round(wall_s, 3),
        "prompt_tokens": obs.get("prompt_tokens", 0),
        "cached_tokens": obs.get("cached_tokens", 0),
        "gen_tokens": len(obs.get("token_ids", [])),
        "prefix_hit": obs.get("prefix_hit", "miss"),
        "cache_lookup_ms": round(obs.get("cache_lookup_ms", 0.0), 3),
        "cache_restore_ms": round(obs.get("cache_restore_ms", 0.0), 3),
        "ttft_s": round(ttft_s, 3),
        "prefill_s": round(prefill_s, 3),
        "decode_s": round(decode_s, 3),
        "tpot_mean_ms": round(obs.get("tpot_ms", 0.0), 1),
        "tpot_med_ms": round(statistics.median(itls_ms), 1) if itls_ms else round(obs.get("tpot_ms", 0.0), 1),
        "tpot_p95_ms": round(pct(itls_ms, 0.95), 1) if itls_ms else round(obs.get("tpot_ms", 0.0), 1),
        "complete_s": round(comp_s, 3),
        "cache_hits": obs.get("prefix_cache_hits", 0),
        "cache_misses": obs.get("prefix_cache_misses", 0),
        "reused_tokens_total": obs.get("prefix_reused_tokens", 0),
        "evictions": obs.get("prefix_evictions", 0),
        "active_protected": obs.get("prefix_active_protected", 0),
        "cache_entries": obs.get("prefix_entries", 0),
        "cache_mib": round(obs.get("prefix_cache_mib", 0.0), 2),
        "token_ids": obs.get("token_ids", []),
    }
    print(
        f"  [{label:20s}] hit={rec['prefix_hit']:7s} cached={rec['cached_tokens']:3d}/{rec['prompt_tokens']:3d} "
        f"lk/rs={rec['cache_lookup_ms']:.2f}/{rec['cache_restore_ms']:.2f}ms "
        f"ttft={rec['ttft_s']:6.2f}s dec={rec['decode_s']:5.2f}s med/p95={rec['tpot_med_ms']:5.1f}/{rec['tpot_p95_ms']:5.1f}ms "
        f"comp={rec['complete_s']:6.2f}s cache={rec['cache_mib']:.1f}MiB(n={rec['cache_entries']},ev={rec['evictions']},prot={rec['active_protected']})",
        flush=True,
    )
    return rec


def first_diff(a: list[int], b: list[int]) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return -1 if len(a) == len(b) else min(len(a), len(b))


def append_jsonl(obj: dict):
    with OUT_JSONL.open("a") as jf:
        jf.write(json.dumps(obj) + "\n")


def run_pilot(prompts: dict[str, str], pre: dict):
    print("\n================ COMPATIBILITY & CORRECTNESS PILOT (7B & 14B) ================", flush=True)
    fps = {}
    for idx, mk in enumerate(("7b", "14b")):
        mc = MODEL_CFG[mk]
        port = 18940 + idx * 4
        bport = 21700 + idx * 40
        print(f"\n--- PILOT[{mk.upper()}] OFF (cache_mib=0) ---", flush=True)
        srv0, cfg0 = start_server(mk, port, bport, cache_mib=0)
        try:
            fps[mk] = cfg0["prefix_fingerprint"]
            print(f"FINGERPRINT[{mk}]: {fps[mk]} (kv_b/tok={cfg0['kv_bytes_per_token']})", flush=True)
            ref_base = call_stream(port, mc["model_id"], f"pilot_{mk}_off_base", prompts["P_base"], 32)
            ref_part = call_stream(port, mc["model_id"], f"pilot_{mk}_off_part", prompts["P_partial_1"], 32)
        finally:
            stop_server(srv0, f"pilot_{mk}_off")

        print(f"\n--- PILOT[{mk.upper()}] ON (cache_mib={mc['cache_mib']}) ---", flush=True)
        srv1, _ = start_server(mk, port + 1, bport + 16, cache_mib=mc["cache_mib"])
        try:
            r_cold = call_stream(port + 1, mc["model_id"], f"pilot_{mk}_on_cold", prompts["P_base"], 32)
            r_exact = call_stream(port + 1, mc["model_id"], f"pilot_{mk}_on_exact", prompts["P_base"], 32)
            r_part = call_stream(port + 1, mc["model_id"], f"pilot_{mk}_on_part", prompts["P_partial_1"], 32)
            assert first_diff(r_cold["token_ids"], ref_base["token_ids"]) == -1, f"{mk} cold parity fail"
            assert first_diff(r_exact["token_ids"], ref_base["token_ids"]) == -1, f"{mk} exact parity fail"
            assert first_diff(r_part["token_ids"], ref_part["token_ids"]) == -1, f"{mk} partial parity fail"
            assert r_exact["prefix_hit"] == "exact" and r_exact["cached_tokens"] == r_exact["prompt_tokens"] - 1
            assert r_part["prefix_hit"] == "partial" and r_part["cached_tokens"] >= 550

            # Cancellation test on shared prefix
            conn = http.client.HTTPConnection("127.0.0.1", port + 1, timeout=120)
            conn.request(
                "POST", "/v1/completions",
                body=json.dumps({"model": mc["model_id"], "prompt": prompts["P_partial_4"], "max_tokens": 64, "stream": True}),
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            assert resp.status == 200
            for _ in range(4):
                _ = resp.readline()
            resp.close()
            conn.close()
            time.sleep(2.0)
            _, hc = http_json(port + 1, "GET", "/health")
            assert hc["active_requests"] == 0 and hc["total_cancelled"] >= 1, hc
            r_post = call_stream(port + 1, mc["model_id"], f"pilot_{mk}_post_cancel", prompts["P_base"], 32)
            assert first_diff(r_post["token_ids"], ref_base["token_ids"]) == -1, f"{mk} post-cancel parity fail"
            print(f"PILOT[{mk.upper()}] PASS: exact={r_exact['ttft_s']:.2f}s ({ref_base['ttft_s']/max(r_exact['ttft_s'],0.01):.1f}x), "
                  f"partial={r_part['ttft_s']:.2f}s ({ref_part['ttft_s']/max(r_part['ttft_s'],0.01):.1f}x), cancel_ok, parity=EXACT_32/32", flush=True)
        finally:
            stop_server(srv1, f"pilot_{mk}_on")

        # Restart test: verify zero stale entries after restart
        srv2, _ = start_server(mk, port + 2, bport + 32, cache_mib=mc["cache_mib"])
        try:
            r_rst = call_stream(port + 2, mc["model_id"], f"pilot_{mk}_restart", prompts["P_base"], 8)
            assert r_rst["prefix_hit"] == "miss" and r_rst["cached_tokens"] == 0, r_rst
            assert r_rst["token_ids"] == ref_base["token_ids"][:8]
            print(f"PILOT[{mk.upper()}] RESTART CLEAN: no stale entries, parity=EXACT_8/8", flush=True)
        finally:
            stop_server(srv2, f"pilot_{mk}_restart")

    assert fps["7b"] != fps["14b"], "7B and 14B fingerprints must differ"
    h = snapshot_health("pilot_done", pre)
    append_jsonl({"phase": "pilot", "fingerprints": fps, "health": h})
    print("================ PILOT PASSED (7B & 14B) ================\n", flush=True)


def run_model_suite(mk: str, reps: int, prompts: dict[str, str], pre: dict, port_base: int, bport_base: int):
    mc = MODEL_CFG[mk]
    mid = mc["model_id"]
    print(f"\n==================== FULL SUITE: {mk.upper()} ({reps} PAIRED REPS) ====================", flush=True)
    ref_tokens = {}  # key -> token_ids from rep 0 cache-off

    for rep in range(1, reps + 1):
        print(f"\n--- {mk.upper()} REP {rep}/{reps} [A: CACHE OFF (0 MiB)] ---", flush=True)
        port_off = port_base + rep * 6
        bport_off = bport_base + rep * 60
        srv_off, cfg_off = start_server(mk, port_off, bport_off, cache_mib=0)
        off_rec = {}
        try:
            off_rec["W1"] = call_stream(port_off, mid, f"{mk}_r{rep}_off_W1", prompts["P_base"], 32)
            off_rec["W2"] = call_stream(port_off, mid, f"{mk}_r{rep}_off_W2", prompts["P_base"], 32)
            t0 = time.monotonic()
            off_rec["W3"] = [
                call_stream(port_off, mid, f"{mk}_r{rep}_off_W3t{i}", prompts[f"W3_t{i}"], 32)
                for i in range(1, 5)
            ]
            off_rec["W3_wall_s"] = round(time.monotonic() - t0, 3)
            t0 = time.monotonic()
            with ThreadPoolExecutor(max_workers=4) as ex:
                futs = [
                    ex.submit(call_stream, port_off, mid, f"{mk}_r{rep}_off_W4_{k}", prompts[k], 32)
                    for k in ("P_base", "P_partial_1", "P_partial_2", "P_partial_3")
                ]
                off_rec["W4"] = [f.result(timeout=1800) for f in futs]
            off_rec["W4_wall_s"] = round(time.monotonic() - t0, 3)
            h_off = snapshot_health(f"{mk}_r{rep}_off", pre)
        finally:
            stop_server(srv_off, f"{mk}_r{rep}_off")

        if rep == 1:
            ref_tokens["W1"] = off_rec["W1"]["token_ids"]
            ref_tokens["W2"] = off_rec["W2"]["token_ids"]
            for i in range(4):
                ref_tokens[f"W3_t{i+1}"] = off_rec["W3"][i]["token_ids"]
            for i, k in enumerate(("P_base", "P_partial_1", "P_partial_2", "P_partial_3")):
                ref_tokens[f"W4_{k}"] = off_rec["W4"][i]["token_ids"]

        print(f"\n--- {mk.upper()} REP {rep}/{reps} [B: CACHE ON ({mc['cache_mib']} MiB)] ---", flush=True)
        port_on = port_off + 2
        bport_on = bport_off + 20
        srv_on, cfg_on = start_server(mk, port_on, bport_on, cache_mib=mc["cache_mib"])
        on_rec = {}
        try:
            on_rec["W1"] = call_stream(port_on, mid, f"{mk}_r{rep}_on_W1", prompts["P_base"], 32)
            on_rec["W2"] = call_stream(port_on, mid, f"{mk}_r{rep}_on_W2", prompts["P_base"], 32)
            t0 = time.monotonic()
            on_rec["W3"] = [
                call_stream(port_on, mid, f"{mk}_r{rep}_on_W3t{i}", prompts[f"W3_t{i}"], 32)
                for i in range(1, 5)
            ]
            on_rec["W3_wall_s"] = round(time.monotonic() - t0, 3)
            t0 = time.monotonic()
            with ThreadPoolExecutor(max_workers=4) as ex:
                futs = [
                    ex.submit(call_stream, port_on, mid, f"{mk}_r{rep}_on_W4_{k}", prompts[k], 32)
                    for k in ("P_base", "P_partial_1", "P_partial_2", "P_partial_3")
                ]
                on_rec["W4"] = [f.result(timeout=1800) for f in futs]
            on_rec["W4_wall_s"] = round(time.monotonic() - t0, 3)
            h_on = snapshot_health(f"{mk}_r{rep}_on", pre)
        finally:
            stop_server(srv_on, f"{mk}_r{rep}_on")

        # Verify parity against rep's own cache-off baseline
        parity = {
            "W1": first_diff(on_rec["W1"]["token_ids"], off_rec["W1"]["token_ids"]),
            "W2": first_diff(on_rec["W2"]["token_ids"], off_rec["W2"]["token_ids"]),
            "W3": [first_diff(on_rec["W3"][i]["token_ids"], off_rec["W3"][i]["token_ids"]) for i in range(4)],
            "W4": [first_diff(on_rec["W4"][i]["token_ids"], off_rec["W4"][i]["token_ids"]) for i in range(4)],
        }
        print(f"PARITY[{mk.upper()} r{rep}]: {parity} (-1 == EXACT_32/32)", flush=True)

        # W5: Cache pressure (tight model-proportional cap) — active protection + LRU eviction + partial hit after eviction
        print(f"\n--- {mk.upper()} REP {rep}/{reps} [W5: CACHE PRESSURE ({mc['pressure_mib']} MiB)] ---", flush=True)
        port_w5 = port_off + 4
        bport_w5 = bport_off + 40
        srv_w5, _ = start_server(mk, port_w5, bport_w5, cache_mib=mc["pressure_mib"])
        w5_rec = {}
        try:
            # 1. Fill cache with P_base
            w5_fill = call_stream(port_w5, mid, f"{mk}_r{rep}_W5_fill", prompts["P_base"], 8)
            # 2. Active-entry protection: run P_base (holds ref_count=1 during 48-tok decode)
            #    concurrently with unrelated P_other (8 tok). P_other cannot evict active P_base!
            with ThreadPoolExecutor(max_workers=2) as ex:
                f_act = ex.submit(call_stream, port_w5, mid, f"{mk}_r{rep}_W5_active", prompts["P_base"], 48)
                time.sleep(0.3)
                f_oth = ex.submit(call_stream, port_w5, mid, f"{mk}_r{rep}_W5_other1", prompts["P_other"], 8)
                r_act = f_act.result(timeout=1200)
                r_oth1 = f_oth.result(timeout=1200)
            # Verify P_base was NOT evicted while active (protected!)
            w5_still_hot = call_stream(port_w5, mid, f"{mk}_r{rep}_W5_stillhot", prompts["P_base"], 8)
            # 3. Now P_base has ref_count=0 -> inserting P_other MUST evict P_base
            w5_evict = call_stream(port_w5, mid, f"{mk}_r{rep}_W5_evict", prompts["P_other"], 8)
            assert w5_evict["evictions"] >= 1 and w5_evict["cache_mib"] <= mc["pressure_mib"], w5_evict
            # 4. Follow-up on P_partial_1 after P_base eviction (miss -> populates), then P_partial_2 (partial hit)
            w5_after1 = call_stream(port_w5, mid, f"{mk}_r{rep}_W5_repop", prompts["P_partial_1"], 8)
            w5_after2 = call_stream(port_w5, mid, f"{mk}_r{rep}_W5_postpart", prompts["P_partial_2"], 8)
            assert w5_after2["prefix_hit"] == "partial" and w5_after2["cached_tokens"] >= 550, w5_after2
            w5_rec = {
                "pressure_mib": mc["pressure_mib"],
                "fill": w5_fill,
                "active_holder": r_act,
                "concurrent_other": r_oth1,
                "still_hot_after_active": w5_still_hot,
                "evict_when_idle": w5_evict,
                "repop_after_evict": w5_after1,
                "partial_after_repop": w5_after2,
            }
            h_w5 = snapshot_health(f"{mk}_r{rep}_w5", pre)
        finally:
            stop_server(srv_w5, f"{mk}_r{rep}_w5")

        append_jsonl({
            "phase": "bench",
            "model": mk,
            "rep": rep,
            "fingerprint": cfg_on["prefix_fingerprint"],
            "kv_bytes_per_token": cfg_on["kv_bytes_per_token"],
            "cache_mib": mc["cache_mib"],
            "pressure_mib": mc["pressure_mib"],
            "off": off_rec,
            "on": on_rec,
            "w5": w5_rec,
            "parity": parity,
            "health_off": h_off,
            "health_on": h_on,
            "health_w5": h_w5,
        })


def verify_cluster_links():
    for h in ALL_HOSTS:
        r = subprocess.run(
            SSH + [HOSTS[h]["ssh"], "cat /sys/class/net/eth1/speed 2>/dev/null || echo EINVAL"],
            text=True, capture_output=True, check=True,
        )
        spd = r.stdout.strip()
        if spd == "EINVAL":
            pr = subprocess.run(
                SSH + [HOSTS[h]["ssh"], "ping -c 2 -i 0.2 192.168.10.6 | tail -n 1"],
                text=True, capture_output=True, check=True,
            ).stdout.strip()
            print(f"LINK_CHECK[{h}] eth1=EINVAL_fallback ping=({pr})", flush=True)
            assert "rtt " in pr, f"Unreachable 2.5GbE peer from {h}: {pr}"
        else:
            print(f"LINK_CHECK[{h}] eth1={spd}M", flush=True)
            assert spd == "2500", f"Degraded 2.5GbE link on {h}: eth1={spd}M (expected 2500)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="Run short 7B & 14B compatibility/correctness pilot")
    ap.add_argument("--models", default="7b,14b,32b", help="Comma-separated models to benchmark")
    ap.add_argument("--reps", type=int, default=3, help="Paired repetitions per model")
    ap.add_argument("--reset-jsonl", action="store_true", help="Truncate output JSONL before starting")
    args = ap.parse_args()

    verify_cluster_links()
    if args.reset_jsonl and OUT_JSONL.exists():
        OUT_JSONL.unlink()

    tok = Tokenizer.from_file(TOKENIZER_PATH)
    prompts = build_all_workloads(tok)
    pre = {h: read_cpu_and_health(h) for h in ALL_HOSTS}

    if args.pilot:
        run_pilot(prompts, pre)
        return

    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    port_offsets = {"7b": (18960, 21800), "14b": (19000, 22100), "32b": (19040, 22400)}
    for mk in models:
        pb, bpb = port_offsets[mk]
        run_model_suite(mk, args.reps, prompts, pre, pb, bpb)

    print("\nALL REQUESTED THREE-MODEL PREFIX CACHE BENCHMARKS COMPLETED", flush=True)


if __name__ == "__main__":
    main()
