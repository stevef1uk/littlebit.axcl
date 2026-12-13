#!/usr/bin/env python3
"""Controlled 32B TP-4 HTTP concurrency benchmark (1 vs 2 vs 4 simultaneous
streaming requests at max_pos=1024, max_slots=4, prefill_chunk=16, max_tokens=32).
Captures aggregate throughput, TTFT, TPOT, completion latency, determinism across
batch sizes, and per-Pi live VmRSS/VmHWM, swap delta, temp, and throttling."""

import http.client
import json
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from cpu7b_multiseq_bench_20261213 import HOSTS, PROMPTS, SSH, TOKENIZER_PATH, read_cpu_and_health
from cpu_tp4_humaneval_20261213 import MODEL_SPECS, SERVER_PY

HTTP_PORT = 18895
BASE_PORT = 21000
ALL_HOSTS = ["rpi5d", "rpi58", "rpi4-4", "rpi5b"]


def http_json(method, path, payload=None, timeout=300):
    conn = http.client.HTTPConnection("127.0.0.1", HTTP_PORT, timeout=timeout)
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    body = json.dumps(payload) if payload is not None else None
    conn.request(method, path, body=body, headers=headers)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    conn.close()
    return resp.status, json.loads(raw) if raw.strip() else None


def http_stream(prompt_text: str, max_tokens: int = 32, timeout: int = 300):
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
    assert resp.status == 200, f"HTTP {resp.status}"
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
    assert saw_done, "missing [DONE]"
    return {"wall_ms": (time.monotonic() - t0) * 1000.0, "obs": chunks[-1].get("x_littlebit", {})}


def snapshot_rss_and_health(label: str, pre_health: dict):
    for h in ALL_HOSTS:
        st = read_cpu_and_health(h)
        rss_out = subprocess.run(
            SSH + [HOSTS[h]["ssh"], "pid=$(pgrep -f '[t]p-daemon' | head -n1); grep -E 'VmRSS|VmHWM' /proc/$pid/status 2>/dev/null | awk '{printf \"%s=%dMiB \", $1, $2/1024}'"],
            text=True, capture_output=True, check=True,
        ).stdout.strip()
        dswap = st["swap_kib"] - pre_health[h]["swap_kib"]
        print(
            f"HEALTH[{label}] {h} {rss_out}avail_mib={st['avail_kib']//1024} "
            f"swap_kib={st['swap_kib']} (delta={dswap:+d}) temp_c={st['temp_c']} throttle={st['throttle']}",
            flush=True,
        )


def main():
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

        # 1. conc=1
        print("\n=== 32B TP-4 CONC=1 (p0, slots=4, max_pos=1024) ===", flush=True)
        t0 = time.monotonic()
        r1 = http_stream(PROMPTS["p0"], 32)
        w1 = time.monotonic() - t0
        p0_ref = r1["obs"]["token_ids"]
        print(
            f"CONC=1 wall={w1:.2f}s agg_tok_s={len(p0_ref)/w1:.3f} "
            f"ttft={r1['obs']['ttft_ms']:.0f}ms tpot={r1['obs']['tpot_ms']:.1f}ms "
            f"complete={r1['obs']['complete_ms']:.0f}ms gen={len(p0_ref)}",
            flush=True,
        )
        snapshot_rss_and_health("CONC1", pre)

        # 2. conc=2
        print("\n=== 32B TP-4 CONC=2 (p0, p1 simultaneous) ===", flush=True)
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(http_stream, PROMPTS[f"p{i}"], 32) for i in range(2)]
            res2 = [f.result(timeout=300) for f in futs]
        w2 = time.monotonic() - t0
        tot2 = sum(len(r["obs"]["token_ids"]) for r in res2)
        p0_match2 = (res2[0]["obs"]["token_ids"] == p0_ref)
        print(
            f"CONC=2 wall={w2:.2f}s tot_tok={tot2} agg_tok_s={tot2/w2:.3f} "
            f"mean_ttft={sum(r['obs']['ttft_ms'] for r in res2)/2:.0f}ms "
            f"mean_tpot={sum(r['obs']['tpot_ms'] for r in res2)/2:.1f}ms "
            f"max_comp={max(r['obs']['complete_ms'] for r in res2):.0f}ms "
            f"p0_det={p0_match2}",
            flush=True,
        )
        snapshot_rss_and_health("CONC2", pre)

        # 3. conc=4
        print("\n=== 32B TP-4 CONC=4 (p0..p3 simultaneous) ===", flush=True)
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(http_stream, PROMPTS[f"p{i}"], 32) for i in range(4)]
            res4 = [f.result(timeout=360) for f in futs]
        w4 = time.monotonic() - t0
        tot4 = sum(len(r["obs"]["token_ids"]) for r in res4)
        p0_match4 = (res4[0]["obs"]["token_ids"] == p0_ref)
        for i, r in enumerate(res4):
            o = r["obs"]
            print(
                f"  req p{i}: gen={len(o['token_ids'])} ttft={o['ttft_ms']:.0f}ms "
                f"tpot={o['tpot_ms']:.1f}ms complete={o['complete_ms']:.0f}ms",
                flush=True,
            )
        print(
            f"CONC=4 wall={w4:.2f}s tot_tok={tot4} agg_tok_s={tot4/w4:.3f} "
            f"mean_ttft={sum(r['obs']['ttft_ms'] for r in res4)/4:.0f}ms "
            f"mean_tpot={sum(r['obs']['tpot_ms'] for r in res4)/4:.1f}ms "
            f"max_comp={max(r['obs']['complete_ms'] for r in res4):.0f}ms "
            f"p0_det={p0_match4}",
            flush=True,
        )
        snapshot_rss_and_health("CONC4", pre)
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

    print("\nALL 32B TP-4 CONCURRENCY TESTS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
