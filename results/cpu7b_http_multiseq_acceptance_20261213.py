#!/usr/bin/env python3
"""Four-Pi 7B HTTP Acceptance Suite (Test Plan items 1-8 and 10).

Spawns the 4-Pi multiseq-worker cluster (2 replicas, depth=2, slots=4 per rep,
chunk=16, greedy no-draft) and the new persistent streaming HTTP server on
rpi4-4 (http://192.168.10.4:18890), leaving all existing HTTP services and
baselines completely untouched.
"""

from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from cpu7b_multiseq_bench_20261213 import (
    HOSTS,
    PROMPTS,
    SSH,
    cpu_pct,
    read_cpu_and_health,
    spawn_worker,
)
from cpu7b_pipeline_overlap_bench_20261213 import load_saved_references


HTTP_PORT = 18890
BASE = f"http://{HOSTS['rpi4-4']['ip']}:{HTTP_PORT}"
RPI_PYTHON = "/home/pi/dev/littlebit.axcl/.venv-cpu-service-20261212/bin/python"
DAEMON_BIN = "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/multiseq-pipeline-daemon"
SERVER_PY = "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/multiseq_http_server_20261213.py"
TOKENIZER_RPI = "/home/pi/dev/littlebit.axcl/models/qwen_coder_05b_s4_ctx1024_download_20261211/tokenizer/tokenizer.json"

VARIED_CODING_PROMPTS = [
    "Write a Python function is_palindrome(s) ignoring case and non-alphanumerics.",
    "Write a Python function chunk_list(items, size) yielding fixed-size slices.",
    "Write a Python function top_k_words(text, k=5) using collections.Counter.",
    "Write a Python function safe_div(a, b, default=0.0) handling ZeroDivisionError.",
    "Write a Python function parse_kv_lines(text) returning a dict from 'k=v' lines.",
    "Write a Python function debounce_timestamps(ts, min_gap_ms) keeping spaced events.",
]


def http_json(method, path, payload=None, timeout=180, headers_extra=None):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    if headers_extra:
        headers.update(headers_extra)
    req = Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), json.loads(resp.read().decode())
    except HTTPError as e:
        return e.code, dict(e.headers), json.loads(e.read().decode())


def http_stream(path, payload, timeout=180):
    t0 = time.monotonic()
    req = Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks = []
    first_t = None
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
            obj = json.loads(data)
            if first_t is None:
                first_t = time.monotonic()
            chunks.append(obj)
    t1 = time.monotonic()
    assert done, "SSE stream missing [DONE]"
    return {
        "req_id": req_id,
        "chunks": chunks,
        "client_ttft_ms": (first_t - t0) * 1000.0 if first_t else 0.0,
        "client_complete_ms": (t1 - t0) * 1000.0,
        "obs": chunks[-1].get("x_littlebit", {}),
    }


def start_cluster(base_port, max_queue=4):
    workers = []
    r0_c0, r0_c1, r0_d1 = base_port, base_port + 1, base_port + 2
    r1_c0, r1_c1, r1_d1 = base_port + 10, base_port + 11, base_port + 12

    workers.append(("rpi58", spawn_worker("rpi58", "14:28", False, True, r0_c1, data_port=r0_d1, max_slots=4, name="http_r0s1")))
    workers.append(("rpi5d", spawn_worker("rpi5d", "0:14", True, False, r0_c0, next_ep=f"{HOSTS['rpi58']['ip']}:{r0_d1}", max_slots=4, name="http_r0s0")))
    workers.append(("rpi5b", spawn_worker("rpi5b", "14:28", False, True, r1_c1, data_port=r1_d1, max_slots=4, name="http_r1s1")))
    workers.append(("rpi4-4", spawn_worker("rpi4-4", "0:14", True, False, r1_c0, next_ep=f"{HOSTS['rpi5b']['ip']}:{r1_d1}", max_slots=4, name="http_r1s0")))

    time.sleep(3.0)
    for wname, proc in workers:
        if proc.poll() is not None:
            _, err = proc.communicate(timeout=5)
            raise RuntimeError(f"Worker {wname} exited early: {err}")

    srv_cmd = " ".join([
        RPI_PYTHON, "-u", SERVER_PY,
        "--daemon-bin", DAEMON_BIN,
        "--replica", f"{HOSTS['rpi5d']['ip']}:{r0_c0},{HOSTS['rpi58']['ip']}:{r0_c1}",
        "--replica", f"{HOSTS['rpi4-4']['ip']}:{r1_c0},{HOSTS['rpi5b']['ip']}:{r1_c1}",
        "--tokenizer", TOKENIZER_RPI,
        "--host", "0.0.0.0",
        "--port", str(HTTP_PORT),
        "--pipeline-depth", "2",
        "--max-active-slots", "4",
        "--prefill-chunk", "16",
        "--max-batch-tokens", "16",
        "--max-queue", str(max_queue),
        "--node-health", "rpi4-4=local",
    ])
    srv = subprocess.Popen(
        SSH + [HOSTS["rpi4-4"]["ssh"], srv_cmd],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )

    for _ in range(60):
        try:
            code, _, body = http_json("GET", "/health", timeout=3)
            if code == 200 and body.get("status") == "ok":
                return workers, srv, body
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("HTTP server failed to become healthy on rpi4-4")


def stop_cluster(workers, srv):
    # Send SIGTERM to remote HTTP server so it shuts down daemon + workers cleanly.
    subprocess.run(
        SSH + [HOSTS["rpi4-4"]["ssh"], "pkill -TERM -f multiseq_http_server_20261213.py || true"],
        timeout=10,
    )
    _, srv_err = srv.communicate(timeout=30)
    rc_issues = []
    for wname, proc in workers:
        try:
            _, werr = proc.communicate(timeout=25)
            if proc.returncode != 0:
                rc_issues.append(f"{wname} rc={proc.returncode} err={werr.strip()}")
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            rc_issues.append(f"{wname} timeout")
    if rc_issues:
        raise RuntimeError("Non-zero worker shutdown: " + "; ".join(rc_issues))
    return srv_err


def main():
    refs = load_saved_references()
    all_hosts = ["rpi5d", "rpi58", "rpi4-4", "rpi5b"]
    pre = {h: read_cpu_and_health(h) for h in all_hosts}
    for h, st in pre.items():
        print(f"PRE_HEALTH {h} temp_c={st['temp_c']} throttle={st['throttle']} avail_kib={st['avail_kib']}", flush=True)

    workers, srv, health0 = start_cluster(19400, max_queue=8)
    try:
        print(f"START_OK /health config={health0['config']}", flush=True)

        # GET /v1/models
        code, _, models = http_json("GET", "/v1/models")
        assert code == 200 and models["data"][0]["id"] == "qwen2.5-coder-7b-int4"
        print("PASS [API] GET /v1/models", flush=True)

        # Test 1: Exact token-ID parity (streaming & non-streaming on /v1/completions)
        code, _, ns = http_json("POST", "/v1/completions", {"prompt": PROMPTS["p0"], "max_tokens": 32, "stream": False})
        assert code == 200 and ns["x_littlebit"]["token_ids"] == refs["p0"]
        st = http_stream("/v1/completions", {"prompt": PROMPTS["p0"], "max_tokens": 32, "stream": True})
        assert st["obs"]["token_ids"] == refs["p0"]
        print(f"PASS [T1] Token-ID parity (non-stream & stream == 32/32 ref) ttft={st['obs']['ttft_ms']:.0f}ms complete={st['obs']['complete_ms']:.0f}ms", flush=True)

        # Test 2: Single client streaming /v1/chat/completions
        c1 = http_stream("/v1/chat/completions", {
            "messages": [{"role": "user", "content": VARIED_CODING_PROMPTS[0]}],
            "max_tokens": 32, "stream": True,
        })
        text1 = "".join(ch["choices"][0]["delta"].get("content", "") for ch in c1["chunks"])
        assert len(c1["obs"]["token_ids"]) > 0 and text1.strip()
        print(f"PASS [T2] 1-client chat stream: {len(c1['obs']['token_ids'])} toks ttft={c1['obs']['ttft_ms']:.0f}ms complete={c1['obs']['complete_ms']:.0f}ms", flush=True)

        # Test 3: 4 simultaneous streaming clients (p0..p3) with parity check
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(http_stream, "/v1/completions", {"prompt": PROMPTS[f"p{i}"], "max_tokens": 32, "stream": True})
                for i in range(4)
            ]
            res4 = [f.result(timeout=180) for f in futs]
        wall4 = time.monotonic() - t0
        for i, r in enumerate(res4):
            assert r["obs"]["token_ids"] == refs[f"p{i}"], f"T3 parity fail p{i}"
        tot4 = sum(len(r["obs"]["token_ids"]) for r in res4)
        ttft4 = [r["obs"]["ttft_ms"] for r in res4]
        comp4 = [r["obs"]["complete_ms"] for r in res4]
        print(f"PASS [T3] 4 simultaneous clients: {tot4} toks in {wall4:.2f}s ({tot4/wall4:.3f} tok/s) "
              f"mean_ttft={sum(ttft4)/4:.0f}ms max_ttft={max(ttft4):.0f}ms max_comp={max(comp4):.0f}ms (100% parity)", flush=True)

        # Test 4: 8 simultaneous streaming clients (p0..p3 x 2) with CPU + parity check
        cpu_b = {h: read_cpu_and_health(h) for h in all_hosts}
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [
                ex.submit(http_stream, "/v1/completions", {"prompt": PROMPTS[f"p{i%4}"], "max_tokens": 32, "stream": True})
                for i in range(8)
            ]
            res8 = [f.result(timeout=240) for f in futs]
        wall8 = time.monotonic() - t0
        cpu_a = {h: read_cpu_and_health(h) for h in all_hosts}
        for i, r in enumerate(res8):
            assert r["obs"]["token_ids"] == refs[f"p{i%4}"], f"T4 parity fail {i}"
        tot8 = sum(len(r["obs"]["token_ids"]) for r in res8)
        ttft8 = [r["obs"]["ttft_ms"] for r in res8]
        comp8 = [r["obs"]["complete_ms"] for r in res8]
        cpus = " ".join(f"{h}={cpu_pct(cpu_b[h], cpu_a[h]):.1f}%/{cpu_a[h]['temp_c']}C" for h in all_hosts)
        print(f"PASS [T4] 8 simultaneous clients: {tot8} toks in {wall8:.2f}s ({tot8/wall8:.3f} tok/s) "
              f"mean_ttft={sum(ttft8)/8:.0f}ms max_ttft={max(ttft8):.0f}ms max_comp={max(comp8):.0f}ms (100% parity) | {cpus}", flush=True)

        # Test 5: Mixed short (21 tok) + long (177 tok) staggered by 500ms
        def run_delayed(delay_s, key):
            if delay_s > 0:
                time.sleep(delay_s)
            return http_stream("/v1/completions", {"prompt": PROMPTS[key], "max_tokens": 32, "stream": True})
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_long = ex.submit(run_delayed, 0.0, "long")
            f_short = ex.submit(run_delayed, 0.5, "short")
            r_long = f_long.result(timeout=180)
            r_short = f_short.result(timeout=180)
        assert r_long["obs"]["token_ids"] == refs["long"] and r_short["obs"]["token_ids"] == refs["short"]
        print(f"PASS [T5] Mixed long+short: short_ttft={r_short['obs']['ttft_ms']:.0f}ms short_comp={r_short['obs']['complete_ms']:.0f}ms "
              f"long_ttft={r_long['obs']['ttft_ms']:.0f}ms long_comp={r_long['obs']['complete_ms']:.0f}ms (100% parity)", flush=True)

        # Test 6: Staggered arrivals with 6 varied coding prompts
        def run_varied(idx):
            time.sleep(idx * 1.5)
            return http_stream("/v1/chat/completions", {
                "messages": [{"role": "user", "content": VARIED_CODING_PROMPTS[idx]}],
                "max_tokens": 24, "stream": True,
            })
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=6) as ex:
            res6 = list(ex.map(run_varied, range(6)))
        wall6 = time.monotonic() - t0
        tot6 = sum(len(r["obs"]["token_ids"]) for r in res6)
        print(f"PASS [T6] 6 staggered varied coding prompts: {tot6} toks in {wall6:.2f}s ({tot6/wall6:.3f} tok/s)", flush=True)

        # Test 7: Cancellation during prefill (/cancel) AND during decode (TCP disconnect)
        # 7a: Cancel during prefill via explicit /v1/requests/<id>/cancel
        prefill_id = "cancel-prefill-test-1"
        def submit_long_cancel():
            return http_json("POST", "/v1/completions", {"prompt": PROMPTS["long"], "max_tokens": 32, "stream": False},
                             headers_extra={"X-Request-Id": prefill_id})
        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(submit_long_cancel)
            time.sleep(0.6)
            ccode, _, cbody = http_json("POST", f"/v1/requests/{prefill_id}/cancel")
            assert ccode == 200
            rc_code, _, rc_body = fut.result(timeout=60)
            assert rc_code == 499, (rc_code, rc_body)

        # 7b: Cancel during decode via abrupt TCP disconnect
        conn = http.client.HTTPConnection(HOSTS["rpi4-4"]["ip"], HTTP_PORT, timeout=60)
        conn.request("POST", "/v1/completions",
                     body=json.dumps({"prompt": PROMPTS["short"], "max_tokens": 64, "stream": True}),
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        assert resp.status == 200
        _ = resp.readline()
        _ = resp.readline()
        resp.close()
        conn.close()
        time.sleep(2.0)
        _, _, h_after_cancel = http_json("GET", "/health")
        assert h_after_cancel["active_requests"] == 0 and h_after_cancel["total_cancelled"] >= 2, h_after_cancel
        print(f"PASS [T7] Cancellation (prefill + decode disconnect): active=0 total_cancelled={h_after_cancel['total_cancelled']}", flush=True)

        # Test 8: Queue saturation & 429 overload (max_queue=8 + 8 active slots -> 20 simultaneous)
        def fire_overload(i):
            return http_json("POST", "/v1/completions", {"prompt": PROMPTS[f"p{i%4}"], "max_tokens": 16, "stream": False})
        with ThreadPoolExecutor(max_workers=20) as ex:
            outs = list(ex.map(fire_overload, range(20)))
        codes = [c for c, _, _ in outs]
        assert 429 in codes and 200 in codes, f"Expected mix of 200 and 429, got {codes}"
        # Verify overload response has structured error + request_id
        err429 = [b for c, _, b in outs if c == 429][0]
        assert err429["error"]["code"] == "queue_full" and err429["error"]["request_id"]
        print(f"PASS [T8] Queue saturation overload: 200s={codes.count(200)} 429s={codes.count(429)}", flush=True)

        _, _, h_final = http_json("GET", "/health")
        print(f"HEALTH_BEFORE_RESTART active={h_final['active_requests']} queued={h_final['queued_requests']} "
              f"completed={h_final['total_completed']} cancelled={h_final['total_cancelled']} "
              f"errors={h_final['total_errors']} agg_tok_s={h_final['agg_tok_s']}", flush=True)
    finally:
        stop_cluster(workers, srv)

    # Test 10: Verify clean stop (0 leftover processes) + full restart & recovery
    for h in all_hosts:
        out = subprocess.run(SSH + [HOSTS[h]["ssh"], "pgrep -a multiseq || echo CLEAN"], text=True, capture_output=True, check=True).stdout.strip()
        assert out == "CLEAN", f"Leftover processes on {h}: {out}"
    print("PASS [T10a] Clean shutdown verified (0 leftover processes, all rc=0)", flush=True)

    workers2, srv2, _ = start_cluster(19440, max_queue=16)
    try:
        st_rec = http_stream("/v1/completions", {"prompt": PROMPTS["p0"], "max_tokens": 32, "stream": True})
        assert st_rec["obs"]["token_ids"] == refs["p0"]
        print("PASS [T10b] Restart & recovery verified (32/32 exact token-ID parity)", flush=True)
    finally:
        stop_cluster(workers2, srv2)

    for h in all_hosts:
        st = read_cpu_and_health(h)
        out = subprocess.run(SSH + [HOSTS[h]["ssh"], "pgrep -a multiseq || echo CLEAN"], text=True, capture_output=True, check=True).stdout.strip()
        assert out == "CLEAN", f"Leftover processes on {h}: {out}"
        print(f"POST_HEALTH {h} temp_c={st['temp_c']} throttle={st['throttle']} avail_kib={st['avail_kib']} procs=CLEAN", flush=True)

    print("\nALL ACCEPTANCE TESTS (1-8 AND 10) PASSED ON FOUR-PI 7B CLUSTER", flush=True)


if __name__ == "__main__":
    main()
