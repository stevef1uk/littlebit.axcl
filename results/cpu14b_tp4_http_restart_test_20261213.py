#!/usr/bin/env python3
"""14B TP-4 HTTP full restart + post-restart 2-concurrent-request parity test.
Preserves cpu14b_tp4_http_acceptance_20261213.py and its log untouched."""

import http.client
import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from cpu7b_multiseq_bench_20261213 import HOSTS, PROMPTS, SSH, TOKENIZER_PATH, read_cpu_and_health
from cpu14b_tp4_http_acceptance_20261213 import RANK_SPECS

HTTP_PORT = 18892
SERVER_SCRIPT = "/home/stevef/dev/littlebit.axcl/server/tp14b_http_server_20261213.py"
REF_JSON = "/home/stevef/dev/littlebit.axcl/results/cpu14b_omen_reference_20261213.json"
ALL_HOSTS = ["rpi5d", "rpi58", "rpi4-4", "rpi5b"]


def http_json(method, path, payload=None, timeout=180):
    conn = http.client.HTTPConnection("127.0.0.1", HTTP_PORT, timeout=timeout)
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    body = json.dumps(payload) if payload is not None else None
    conn.request(method, path, body=body, headers=headers)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    conn.close()
    return resp.status, json.loads(raw) if raw.strip() else None


def http_stream(path, payload, timeout=180):
    conn = http.client.HTTPConnection("127.0.0.1", HTTP_PORT, timeout=timeout)
    conn.request("POST", path, body=json.dumps(payload), headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    assert resp.status == 200, f"HTTP {resp.status}"
    req_id = resp.getheader("X-Request-Id")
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
    return {"req_id": req_id, "chunks": len(chunks), "obs": chunks[-1].get("x_littlebit", {})}


def start_server(base_port: int):
    cmd = [
        sys.executable, "-u", SERVER_SCRIPT,
        "--tokenizer", TOKENIZER_PATH,
        "--model-config", "qwen2_5_coder_14b",
        "--model-id", "qwen2.5-coder-14b-int4-tp4",
        "--host", "127.0.0.1", "--port", str(HTTP_PORT),
        "--base-port", str(base_port),
        "--max-pos", "512",
        "--max-slots", "4", "--prefill-chunk", "16",
        "--max-batch-tokens", "16", "--max-queue", "4",
        "--threads", "4",
    ]
    for spec in RANK_SPECS:
        cmd.extend(["--rank-spec", spec])
    srv = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline:
        try:
            code, body = http_json("GET", "/health", timeout=5)
            if code == 200 and body and body.get("status") == "ok":
                return srv, body
        except Exception:
            if srv.poll() is not None:
                _, err = srv.communicate()
                raise RuntimeError(f"server exited early: {err}")
            time.sleep(0.5)
    raise RuntimeError("server did not become healthy within 90s")


def stop_and_verify_clean(srv, label: str):
    srv.send_signal(signal.SIGTERM)
    _, serr = srv.communicate(timeout=40)
    if srv.returncode != 0:
        raise RuntimeError(f"{label} server non-zero exit {srv.returncode}: {serr}")
    for h in ALL_HOSTS:
        st = read_cpu_and_health(h)
        out = subprocess.run(
            SSH + [HOSTS[h]["ssh"], "pgrep -af '[t]p-daemon' || echo CLEAN"],
            text=True, capture_output=True, check=True,
        ).stdout.strip()
        assert out == "CLEAN", f"Leftover tp-daemon on {h} after {label}: {out}"
        print(
            f"CLEAN_CHECK[{label}] {h} temp_c={st['temp_c']} throttle={st['throttle']} "
            f"avail_mib={st['avail_kib']//1024} procs=CLEAN",
            flush=True,
        )


def main():
    with open(REF_JSON) as f:
        refs = json.load(f)["prompts"]

    print("=== PHASE 1: INITIAL START + PRE-RESTART PARITY ===", flush=True)
    srv1, h1 = start_server(base_port=20100)
    try:
        r0 = http_stream("/v1/completions", {"prompt": PROMPTS["p0"], "max_tokens": 32, "stream": True})
        assert r0["obs"]["token_ids"] == refs["p0"]["token_ids"], "pre-restart p0 mismatch"
        print(
            f"PASS [PRE-RESTART] p0 EXACT 32/32 chunks={r0['chunks']} "
            f"ttft={r0['obs']['ttft_ms']:.0f}ms complete={r0['obs']['complete_ms']:.0f}ms",
            flush=True,
        )
    finally:
        stop_and_verify_clean(srv1, "PRE_RESTART_STOP")

    time.sleep(2.0)

    print("\n=== PHASE 2: FULL 4-RANK RESTART + 2 SIMULTANEOUS STREAMING REQUESTS ===", flush=True)
    srv2, h2 = start_server(base_port=20140)
    try:
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(http_stream, "/v1/completions", {"prompt": PROMPTS["p0"], "max_tokens": 32, "stream": True})
            f1 = ex.submit(http_stream, "/v1/completions", {"prompt": PROMPTS["p1"], "max_tokens": 32, "stream": True})
            res0, res1 = f0.result(timeout=180), f1.result(timeout=180)
        wall = time.monotonic() - t0
        assert res0["obs"]["token_ids"] == refs["p0"]["token_ids"], "post-restart p0 mismatch"
        assert res1["obs"]["token_ids"] == refs["p1"]["token_ids"], "post-restart p1 mismatch"
        _, hf = http_json("GET", "/health")
        assert hf["active_requests"] == 0 and hf["queued_requests"] == 0, hf
        print(
            f"PASS [POST-RESTART 2-CONCURRENT] p0 & p1 BOTH EXACT 32/32 in {wall:.2f}s "
            f"({64.0/wall:.3f} agg tok/s) "
            f"p0_ttft={res0['obs']['ttft_ms']:.0f}ms p1_ttft={res1['obs']['ttft_ms']:.0f}ms "
            f"active={hf['active_requests']} completed={hf['total_completed']}",
            flush=True,
        )
    finally:
        stop_and_verify_clean(srv2, "POST_RESTART_STOP")

    print("\nALL 14B TP-4 HTTP RESTART + 2-CONCURRENT PARITY CHECKS PASSED", flush=True)


if __name__ == "__main__":
    main()
