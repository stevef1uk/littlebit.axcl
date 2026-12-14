#!/usr/bin/env python3
"""Phase B: Controlled prefill_chunk sweep (16 vs 8 vs 4) on 32B TP-4 HTTP
(4 Pis, 32B INT4, max_slots=4, conc=4, max_pos=1024, FP32 KV, SRPF, greedy).
Captures TTFT, completion, mean/p95 TPOT, decode TPOT during vs after peer
prefill, queue/admit delay, token-ID parity, and per-node RSS/swap/temp/throttle."""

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

from cpu7b_multiseq_bench_20261213 import HOSTS, PROMPTS, SSH, TOKENIZER_PATH, read_cpu_and_health
from cpu_tp4_humaneval_20261213 import MODEL_SPECS, SERVER_PY
from cpu32b_tp4_longprompt_conc4_20261213 import build_long_coding_prompts

ALL_HOSTS = ["rpi5d", "rpi58", "rpi4-4", "rpi5b"]
REF_JSON = "/home/stevef/dev/littlebit.axcl/results/cpu32b_omen_reference_20261213.json"
OUT_JSONL = Path("/home/stevef/dev/littlebit.axcl/results/cpu32b_prefill_chunk_sweep_20261213.jsonl")


def http_json(port: int, method: str, path: str, payload=None, timeout: int = 1200):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    body = json.dumps(payload) if payload is not None else None
    conn.request(method, path, body=body, headers=headers)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    conn.close()
    return resp.status, json.loads(raw) if raw.strip() else None


def http_stream_timed(port: int, label: str, prompt_text: str, max_tokens: int,
                      t_workload0: float, delay_s: float = 0.0, timeout: int = 1800):
    if delay_s > 0:
        time.sleep(delay_s)
    t_req0 = time.monotonic()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    payload = {
        "model": "qwen2.5-coder-32b-int4-tp4",
        "prompt": prompt_text,
        "max_tokens": max_tokens,
        "stream": True,
    }
    conn.request("POST", "/v1/completions", body=json.dumps(payload), headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    assert resp.status == 200, f"HTTP {resp.status} on {label}"
    chunks = []
    tok_abs_ts = []  # monotonic timestamps relative to t_workload0
    saw_done = False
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
            tok_abs_ts.append(now - t_workload0)
    resp.close()
    conn.close()
    assert saw_done, f"missing [DONE] on {label}"
    obs = chunks[-1].get("x_littlebit", {})
    req_start_rel = t_req0 - t_workload0
    first_tok_rel = tok_abs_ts[0] if tok_abs_ts else (time.monotonic() - t_workload0)
    itls_ms = [(tok_abs_ts[i] - tok_abs_ts[i - 1]) * 1000.0 for i in range(1, len(tok_abs_ts))]
    return {
        "label": label,
        "req_start_rel_s": req_start_rel,
        "first_tok_rel_s": first_tok_rel,
        "tok_abs_ts_s": tok_abs_ts,
        "itls_ms": itls_ms,
        "wall_ms": (time.monotonic() - t_req0) * 1000.0,
        "obs": obs,
    }


def p95(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[min(len(s) - 1, math.ceil(0.95 * (len(s) - 1)))]


def snapshot_health(tag: str, pre: dict) -> dict:
    snap = {}
    for h in ALL_HOSTS:
        st = read_cpu_and_health(h)
        rss_out = subprocess.run(
            SSH + [HOSTS[h]["ssh"], "pid=$(pgrep -f '[t]p-daemon' | head -n1); grep -E 'VmRSS|VmHWM' /proc/$pid/status 2>/dev/null | awk '{print $1, $2}'"],
            text=True, capture_output=True, check=True,
        ).stdout.strip().splitlines()
        rmap = {}
        for ln in rss_out:
            parts = ln.split()
            if len(parts) == 2:
                rmap[parts[0].rstrip(":")] = int(parts[1]) // 1024
        dswap = st["swap_kib"] - pre[h]["swap_kib"]
        snap[h] = {
            "rss_mib": rmap.get("VmRSS", 0),
            "hwm_mib": rmap.get("VmHWM", 0),
            "avail_mib": st["avail_kib"] // 1024,
            "swap_kib": st["swap_kib"],
            "swap_delta_kib": dswap,
            "temp_c": st["temp_c"],
            "throttle": st["throttle"],
        }
        print(
            f"HEALTH[{tag}] {h} rss={snap[h]['rss_mib']}MiB hwm={snap[h]['hwm_mib']}MiB "
            f"avail={snap[h]['avail_mib']}MiB swap={st['swap_kib']}KiB(delta={dswap:+d}) "
            f"temp={st['temp_c']}C throttle={st['throttle']}",
            flush=True,
        )
    return snap


def summarize_workload(chunk: int, wname: str, res_list: list[dict], wall_s: float):
    # Last peer prefill finishes when the last request emits its first token.
    last_prefill_end_s = max(r["first_tok_rel_s"] for r in res_list)
    tot_gen = sum(len(r["obs"]["token_ids"]) for r in res_list)
    req_summaries = []
    for r in res_list:
        o = r["obs"]
        itls = r["itls_ms"]
        ts = r["tok_abs_ts_s"]
        during = [(ts[i] - ts[i - 1]) * 1000.0 for i in range(1, len(ts)) if ts[i] <= last_prefill_end_s + 0.05]
        after = [(ts[i] - ts[i - 1]) * 1000.0 for i in range(1, len(ts)) if ts[i] > last_prefill_end_s + 0.05]
        s = {
            "label": r["label"],
            "gen_tokens": len(o["token_ids"]),
            "token_ids": o["token_ids"],
            "queue_wait_ms": o.get("queue_wait_ms", 0.0),
            "ttft_s": o["ttft_ms"] / 1000.0,
            "complete_s": o["complete_ms"] / 1000.0,
            "tpot_mean_ms": o["tpot_ms"],
            "tpot_p95_ms": p95(itls),
            "tpot_during_prefill_ms": statistics.mean(during) if during else None,
            "tpot_post_prefill_ms": statistics.mean(after) if after else None,
            "n_during": len(during),
            "n_after": len(after),
        }
        req_summaries.append(s)
        dp_s = f"{s['tpot_during_prefill_ms']:.1f}ms(n={s['n_during']})" if s["tpot_during_prefill_ms"] is not None else "n/a"
        ap_s = f"{s['tpot_post_prefill_ms']:.1f}ms(n={s['n_after']})" if s["tpot_post_prefill_ms"] is not None else "n/a"
        print(
            f"  [chunk={chunk:2d} {wname}] {s['label']:13s} gen={s['gen_tokens']:3d} "
            f"qwait={s['queue_wait_ms']:5.1f}ms ttft={s['ttft_s']:6.1f}s comp={s['complete_s']:6.1f}s "
            f"tpot_mean={s['tpot_mean_ms']:6.1f}ms tpot_p95={s['tpot_p95_ms']:6.1f}ms "
            f"during_pf={dp_s} post_pf={ap_s}",
            flush=True,
        )
    agg = tot_gen / wall_s
    print(
        f"SUMMARY[chunk={chunk:2d} {wname}] wall={wall_s:.2f}s tot_gen={tot_gen} agg_tok_s={agg:.3f} "
        f"ttft_mean={statistics.mean(x['ttft_s'] for x in req_summaries):.1f}s "
        f"ttft_max={max(x['ttft_s'] for x in req_summaries):.1f}s "
        f"tpot_mean={statistics.mean(x['tpot_mean_ms'] for x in req_summaries):.1f}ms "
        f"tpot_p95_max={max(x['tpot_p95_ms'] for x in req_summaries):.1f}ms",
        flush=True,
    )
    return {
        "chunk": chunk,
        "workload": wname,
        "wall_s": round(wall_s, 2),
        "tot_gen": tot_gen,
        "agg_tok_s": round(agg, 3),
        "requests": req_summaries,
    }


def run_chunk_config(chunk: int, port: int, base_port: int, long_prompts: list[tuple[str, str]]):
    print(f"\n==================== PREFILL_CHUNK={chunk} (max_batch_tokens={chunk}, slots=4, max_pos=1024) ====================", flush=True)
    spec = MODEL_SPECS["32b"]
    pre = {h: read_cpu_and_health(h) for h in ALL_HOSTS}

    cmd = [
        sys.executable, "-u", SERVER_PY,
        "--tokenizer", TOKENIZER_PATH,
        "--model-config", spec["model_config"],
        "--model-id", spec["model_id"],
        "--host", "127.0.0.1", "--port", str(port),
        "--base-port", str(base_port),
        "--max-pos", "1024",
        "--max-slots", "4",
        "--prefill-chunk", str(chunk),
        "--max-batch-tokens", str(chunk),
        "--max-queue", "8",
        "--threads", "4",
    ]
    for rs in spec["rank_specs"]:
        cmd.extend(["--rank-spec", rs])

    srv = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    rec = {"chunk": chunk, "workloads": {}, "health": {}, "shutdown_clean": False}
    try:
        deadline = time.monotonic() + 120.0
        while time.monotonic() < deadline:
            if srv.poll() is not None:
                _, err = srv.communicate(timeout=5)
                raise RuntimeError(f"server exited early ({srv.returncode}): {err}")
            try:
                code, body = http_json(port, "GET", "/health", timeout=5)
                if code == 200 and body and body.get("status") == "ok":
                    print(f"SERVER_READY chunk={chunk} config={body['config']}", flush=True)
                    break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("server did not become healthy")

        # Workload 1: 4 simultaneous long coding prompts (~522-559 tok), max_tokens=128
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(http_stream_timed, port, name, text, 128, t0, 0.0, 1800) for name, text in long_prompts]
            res1 = [f.result(timeout=1800) for f in futs]
        w1 = time.monotonic() - t0
        rec["workloads"]["W1_4long"] = summarize_workload(chunk, "W1_4long", res1, w1)
        rec["health"]["W1_4long"] = snapshot_health(f"c{chunk}_W1", pre)

        # Workload 2: Mixed 2 long @ t=0 + 2 short @ t=+0.5s, max_tokens=64
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(http_stream_timed, port, "long_0", long_prompts[0][1], 64, t0, 0.0, 1800),
                ex.submit(http_stream_timed, port, "long_1", long_prompts[1][1], 64, t0, 0.0, 1800),
                ex.submit(http_stream_timed, port, "short_p0", PROMPTS["p0"], 64, t0, 0.5, 1800),
                ex.submit(http_stream_timed, port, "short_p1", PROMPTS["p1"], 64, t0, 0.5, 1800),
            ]
            res2 = [f.result(timeout=1800) for f in futs]
        w2 = time.monotonic() - t0
        rec["workloads"]["W2_mixed"] = summarize_workload(chunk, "W2_mixed", res2, w2)
        rec["health"]["W2_mixed"] = snapshot_health(f"c{chunk}_W2", pre)
    finally:
        srv.send_signal(signal.SIGTERM)
        _, serr = srv.communicate(timeout=40)
        if srv.returncode != 0:
            print(f"SERVER_STDERR(chunk={chunk}):\n{serr}", file=sys.stderr, flush=True)
        all_clean = True
        for h in ALL_HOSTS:
            out = subprocess.run(
                SSH + [HOSTS[h]["ssh"], "pgrep -af '[t]p-daemon' || echo CLEAN"],
                text=True, capture_output=True, check=True,
            ).stdout.strip()
            print(f"SHUTDOWN[chunk={chunk}] {h} procs={out}", flush=True)
            if out != "CLEAN":
                all_clean = False
        rec["shutdown_clean"] = all_clean
        assert all_clean, f"Leftover tp-daemon after chunk={chunk}"
    return rec


def main():
    tok = Tokenizer.from_file(TOKENIZER_PATH)
    long_prompts = build_long_coding_prompts(tok)
    with open(REF_JSON) as f:
        omen_p0_32 = json.load(f)["prompts"]["p0"]["token_ids"]

    configs = [(16, 18896, 21100), (8, 18897, 21140), (4, 18898, 21180)]
    all_recs = []
    with OUT_JSONL.open("w") as jf:
        for chunk, port, bport in configs:
            rec = run_chunk_config(chunk, port, bport, long_prompts)
            all_recs.append(rec)
            jf.write(json.dumps(rec) + "\n")
            jf.flush()

    print("\n==================== PARITY CHECK ACROSS CHUNK SIZES ====================", flush=True)
    base_rec = all_recs[0]  # chunk=16
    for rec in all_recs:
        c = rec["chunk"]
        for wname in ["W1_4long", "W2_mixed"]:
            bmap = {r["label"]: r["token_ids"] for r in base_rec["workloads"][wname]["requests"]}
            for r in rec["workloads"][wname]["requests"]:
                lbl = r["label"]
                got = r["token_ids"]
                exp = bmap[lbl]
                m = sum(1 for a, b in zip(got, exp) if a == b)
                st = "EXACT" if got == exp else f"DIFF({m}/{len(exp)})"
                extra = ""
                if lbl == "short_p0":
                    mref = sum(1 for a, b in zip(got[:32], omen_p0_32) if a == b)
                    extra = f" vs_OMEN_ref={mref}/32"
                print(f"PARITY chunk={c:2d} {wname} {lbl:13s} vs_chunk16={st}{extra}", flush=True)

    print("\nALL 32B PREFILL CHUNK SWEEP TESTS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
