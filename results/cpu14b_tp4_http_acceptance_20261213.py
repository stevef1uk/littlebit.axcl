#!/usr/bin/env python3
"""Four-Pi 14B TP-4 Persistent Streaming HTTP Service Acceptance Suite.

Launches server/tp14b_http_server_20261213.py supervising all 4 TP ranks on
rpi5d, rpi58, rpi4-4, rpi5b and verifies:
  - GET /health, GET /v1/models
  - Exact 32/32 token-ID parity (streaming & non-streaming /v1/completions)
    against independent OMEN single-node 14B reference
  - Streaming /v1/chat/completions coding prompt
  - 4 simultaneous streaming clients (TP-4 + continuous batching, 100% parity)
  - Cancellation during prefill (/cancel) and decode (TCP disconnect)
  - Queue saturation -> 429 overload with structured error + request_id
  - Clean SIGTERM shutdown of all 4 TP ranks (rc=0, zero leftover processes)
"""

from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from cpu7b_multiseq_bench_20261213 import (
    HOSTS,
    PROMPTS,
    SSH,
    TOKENIZER_PATH,
    read_cpu_and_health,
)

REF_JSON = Path("/home/stevef/dev/littlebit.axcl/results/cpu14b_omen_reference_20261213.json")
SERVER_PY = "/home/stevef/dev/littlebit.axcl/server/tp14b_http_server_20261213.py"
HTTP_PORT = 18891
BASE = f"http://127.0.0.1:{HTTP_PORT}"

RANK_SPECS = [
    "stevef@192.168.10.6|192.168.10.6|/home/stevef/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon|/home/stevef/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r0_20261213",
    "pi@192.168.10.3|192.168.10.3|/home/pi/dev/littlebit.axcl/multiseq-build-20261213/tp-daemon|/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r1_20261213",
    "pi@192.168.10.4|192.168.10.4|/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon|/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r2_20261213",
    "pi@192.168.10.2|192.168.10.2|/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon|/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r3_20261213",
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
    assert done, "SSE missing [DONE]"
    return {
        "req_id": req_id,
        "chunks": chunks,
        "wall_ms": (time.monotonic() - t0) * 1000.0,
        "obs": chunks[-1].get("x_littlebit", {}),
    }


def main():
    refs = json.loads(REF_JSON.read_text())["prompts"]
    all_hosts = ["rpi5d", "rpi58", "rpi4-4", "rpi5b"]
    for h in all_hosts:
        st = read_cpu_and_health(h)
        print(f"PRE_HEALTH {h} temp_c={st['temp_c']} throttle={st['throttle']} avail_mib={st['avail_kib']//1024}", flush=True)

    cmd = [
        sys.executable, "-u", SERVER_PY,
        "--tokenizer", TOKENIZER_PATH,
        "--model-config", "qwen2_5_coder_14b",
        "--model-id", "qwen2.5-coder-14b-int4-tp4",
        "--host", "127.0.0.1",
        "--port", str(HTTP_PORT),
        "--base-port", "19860",
        "--max-pos", "512",
        "--max-slots", "4",
        "--prefill-chunk", "16",
        "--max-batch-tokens", "16",
        "--max-queue", "4",
        "--threads", "4",
    ]
    for spec in RANK_SPECS:
        cmd.extend(["--rank-spec", spec])

    srv = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        for _ in range(90):
            if srv.poll() is not None:
                _, err = srv.communicate(timeout=5)
                raise RuntimeError(f"tp14b server exited early ({srv.returncode}): {err}")
            try:
                code, _, h = http_json("GET", "/health", timeout=3)
                if code == 200 and h.get("status") == "ok":
                    print(f"START_OK /health config={h['config']}", flush=True)
                    break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("tp14b HTTP server failed to become healthy")

        # 1. GET /v1/models
        code, _, m = http_json("GET", "/v1/models")
        assert code == 200 and m["data"][0]["id"] == "qwen2.5-coder-14b-int4-tp4"
        print("PASS [API] GET /v1/models", flush=True)

        # 2. Exact 32/32 parity (non-streaming & streaming /v1/completions)
        code, _, ns = http_json("POST", "/v1/completions", {"prompt": PROMPTS["p0"], "max_tokens": 32, "stream": False})
        assert code == 200 and ns["x_littlebit"]["token_ids"] == refs["p0"]["token_ids"]
        st = http_stream("/v1/completions", {"prompt": PROMPTS["p0"], "max_tokens": 32, "stream": True})
        assert st["obs"]["token_ids"] == refs["p0"]["token_ids"]
        print(f"PASS [T1] 14B HTTP parity (non-stream & stream == EXACT 32/32) "
              f"ttft={st['obs']['ttft_ms']:.0f}ms tpot={st['obs']['tpot_ms']:.0f}ms "
              f"complete={st['obs']['complete_ms']:.0f}ms", flush=True)

        # 3. Streaming /v1/chat/completions coding prompt
        chat = http_stream("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Write a concise Python function merge_intervals(intervals) without mutating input."}],
            "max_tokens": 32, "stream": True,
        })
        txt = "".join(c["choices"][0]["delta"].get("content", "") for c in chat["chunks"])
        assert len(chat["obs"]["token_ids"]) > 0 and txt.strip()
        print(f"PASS [T2] 14B chat stream: {len(chat['obs']['token_ids'])} toks "
              f"ttft={chat['obs']['ttft_ms']:.0f}ms tpot={chat['obs']['tpot_ms']:.0f}ms", flush=True)

        # 4. 4 simultaneous streaming clients (TP-4 + continuous batching, 100% parity)
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(http_stream, "/v1/completions", {"prompt": PROMPTS[f"p{i}"], "max_tokens": 32, "stream": True})
                for i in range(4)
            ]
            res4 = [f.result(timeout=180) for f in futs]
        wall4 = time.monotonic() - t0
        for i, r in enumerate(res4):
            assert r["obs"]["token_ids"] == refs[f"p{i}"]["token_ids"], f"T3 parity fail p{i}"
        tot4 = sum(len(r["obs"]["token_ids"]) for r in res4)
        ttfts = [r["obs"]["ttft_ms"] for r in res4]
        comps = [r["obs"]["complete_ms"] for r in res4]
        print(f"PASS [T3] 4 simultaneous 14B clients: {tot4} toks in {wall4:.2f}s ({tot4/wall4:.3f} tok/s) "
              f"mean_ttft={sum(ttfts)/4:.0f}ms max_comp={max(comps):.0f}ms (EXACT 32/32 x4)", flush=True)

        # 5. Cancellation during prefill (/cancel) + decode (TCP disconnect)
        cid = "tp14b-cancel-prefill-1"
        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(http_json, "POST", "/v1/completions",
                            {"prompt": PROMPTS["long"], "max_tokens": 32, "stream": False},
                            180, {"X-Request-Id": cid})
            time.sleep(0.8)
            ccode, _, _ = http_json("POST", f"/v1/requests/{cid}/cancel")
            assert ccode == 200
            rcode, _, _ = fut.result(timeout=60)
            assert rcode == 499, rcode

        conn = http.client.HTTPConnection("127.0.0.1", HTTP_PORT, timeout=60)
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
        _, _, hc = http_json("GET", "/health")
        assert hc["active_requests"] == 0 and hc["total_cancelled"] >= 2, hc
        print(f"PASS [T4] Cancellation (prefill + decode disconnect): active=0 total_cancelled={hc['total_cancelled']}", flush=True)

        # 6. Queue overload (max_queue=4 + 4 active slots -> 12 simultaneous should trigger 429)
        def fire(i):
            return http_json("POST", "/v1/completions", {"prompt": PROMPTS[f"p{i%4}"], "max_tokens": 12, "stream": False})
        with ThreadPoolExecutor(max_workers=12) as ex:
            outs = list(ex.map(fire, range(12)))
        codes = [c for c, _, _ in outs]
        assert 429 in codes and 200 in codes, codes
        err429 = [b for c, _, b in outs if c == 429][0]
        assert err429["error"]["code"] == "queue_full" and err429["error"]["request_id"]
        print(f"PASS [T5] Queue saturation overload: 200s={codes.count(200)} 429s={codes.count(429)}", flush=True)

        _, _, hf = http_json("GET", "/health")
        print(f"HEALTH_FINAL active={hf['active_requests']} queued={hf['queued_requests']} "
              f"completed={hf['total_completed']} cancelled={hf['total_cancelled']} "
              f"errors={hf['total_errors']} mean_ttft_ms={hf['mean_ttft_ms']} p95_ttft_ms={hf['p95_ttft_ms']}", flush=True)
    finally:
        srv.send_signal(signal.SIGTERM)
        _, serr = srv.communicate(timeout=40)
        if srv.returncode != 0:
            print("SERVER STDERR:\n" + serr, file=sys.stderr)
            raise RuntimeError(f"tp14b server non-zero exit: {srv.returncode}")

    for h in all_hosts:
        st = read_cpu_and_health(h)
        out = subprocess.run(SSH + [HOSTS[h]["ssh"], "pgrep -af '[t]p-daemon' || echo CLEAN"],
                             text=True, capture_output=True, check=True).stdout.strip()
        assert out == "CLEAN", f"Leftover tp-daemon on {h}: {out}"
        print(f"POST_HEALTH {h} temp_c={st['temp_c']} throttle={st['throttle']} avail_mib={st['avail_kib']//1024} procs=CLEAN", flush=True)

    print("\nALL 14B TP-4 HTTP ACCEPTANCE TESTS PASSED WITH CLEAN 4-RANK SHUTDOWN", flush=True)


if __name__ == "__main__":
    main()
