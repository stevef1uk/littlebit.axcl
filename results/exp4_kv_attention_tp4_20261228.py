#!/usr/bin/env python3
"""Experiment 4: TP-4 Attention & KV-Cache Optimization Benchmark (512, 2K, 4K, 8K).

Compares:
  - f16_base : existing FP16 KV + per-query-head NEON attention (correctness baseline)
  - f16_gqa  : FP16 KV + Flash-Decoding split-KV + GQA K/V reuse
  - q8_gqa   : INT8 symmetric KV + Flash-Decoding + GQA reuse + NEON SDOT
"""

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import time

from exp1_speculative_tp4_20261228 import (
    EOS_TOKEN,
    MODEL_SPECS,
    REF_JSON,
    SSH,
    cpu_pct,
    read_node_telemetry,
)

NODES = [
    ("rpi5d",  "stevef@192.168.10.6", "192.168.10.6",
     "/home/stevef/dev/littlebit.axcl/exp-bin-20261228/tp-engine-kvopt-exp"),
    ("rpi4-4", "pi@192.168.10.4",     "192.168.10.4",
     "/home/pi/dev/littlebit.axcl/exp-bin-20261228/tp-engine-kvopt-exp"),
    ("rpi5b",  "pi@192.168.10.2",     "192.168.10.2",
     "/home/pi/dev/littlebit.axcl/exp-bin-20261228/tp-engine-kvopt-exp"),
    ("rpi58",  "pi@192.168.10.3",     "192.168.10.3",
     "/home/pi/dev/littlebit.axcl/exp-bin-20261228/tp-engine-kvopt-exp"),
]


def run_kv(model_key, kv_mode, bench_ctx, gen_tokens, req_rows, base_port, max_pos=8192):
    spec = MODEL_SPECS[model_key]
    peers = ",".join(n[2] for n in NODES)
    pre = {n[0]: read_node_telemetry(n[1]) for n in NODES}

    req_path = ""
    if req_rows:
        req_path = f"/tmp/exp4_kv_{model_key}_{kv_mode}.txt"
        subprocess.run(
            SSH + [NODES[0][1], f"cat > {req_path}"],
            input="\n".join(req_rows) + "\n", text=True, check=True, timeout=15,
        )

    procs = []
    for r, (host, target, ip, bpath) in enumerate(NODES):
        sdir = spec["shards"][r]
        cmd = (
            f"OMP_NUM_THREADS=4 {bpath} --rank {r} --world 4 --peers {peers} "
            f"--base-port {base_port} --shard-dir {sdir} --model-config {spec['cfg']} "
            f"--max-pos {max_pos} --prefill-chunk 8 --threads 4 "
            f"--kv-mode {kv_mode} --bench-ctx {bench_ctx} --gen-tokens {gen_tokens}"
        )
        if req_path:
            cmd += f" --requests {req_path}"
        procs.append((host, subprocess.Popen(SSH + [target, cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))

    rank0_out = ""
    rank_mem = {}
    for r, (host, p) in enumerate(procs):
        out, err = p.communicate(timeout=300)
        if p.returncode != 0:
            raise RuntimeError(f"rank {r} ({host}) rc={p.returncode}: {err}")
        if r == 0:
            rank0_out = out.strip()
        for ln in out.splitlines():
            if ln.startswith("RANK_MEM "):
                d = dict(x.split("=", 1) for x in ln.split()[1:])
                rank_mem[host] = float(d["rss_mib"])

    post = {n[0]: read_node_telemetry(n[1]) for n in NODES}
    health = {
        n[0]: {
            "cpu_pct": round(cpu_pct(pre[n[0]], post[n[0]]), 1),
            "temp_c": post[n[0]]["temp_c"],
            "throttle": post[n[0]]["throttle"],
            "rss_mib": rank_mem.get(n[0], 0.0),
        }
        for n in NODES
    }

    kv_bench = None
    kv_req = None
    for ln in rank0_out.splitlines():
        if ln.startswith("KV_BENCH "):
            d = dict(x.split("=", 1) for x in ln.split()[1:])
            kv_bench = {
                "ctx": int(d["ctx"]),
                "med_step_ms": float(d["med_step_ms"]),
                "med_attn_ms": float(d["med_attn_ms"]),
                "med_comm_ms": float(d["med_comm_ms"]),
                "decode_tok_s": float(d["decode_tok_s"]),
                "attn_pct": float(d["attn_pct"]),
            }
        elif ln.startswith("KV_REQ "):
            d = dict(x.split("=", 1) for x in ln.split()[1:])
            kv_req = {
                "ttft_ms": float(d["ttft_ms"]),
                "decode_tok_s": float(d["decode_tok_s"]),
                "avg_attn_ms": float(d["avg_attn_ms"]),
                "tokens": [int(t) for t in d["tokens"].split(",") if t],
            }
    return kv_bench, kv_req, health


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["7b", "14b"], required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--base-port", type=int, default=22900)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    refs = json.loads(REF_JSON.read_text())["prompts"]
    req_rows = [f"0 0 32 {EOS_TOKEN} " + " ".join(map(str, refs["p0"]["prompt_ids"]))]
    contexts = [512, 2048, 4096, 8192]
    modes = ["f16_base", "f16_gqa", "q8_gqa"]

    out = {"model": args.model, "repeats": args.repeats, "parity": {}, "contexts": {}}
    port = args.base_port
    print(f"=== EXP4 ATTENTION & KV-CACHE TP-4: {args.model.upper()} ===", flush=True)

    # 1. Short-context parity & speed check on p0
    base_toks = None
    for m in modes:
        port += 20
        _, kreq, health = run_kv(args.model, m, 0, 32, req_rows, port, max_pos=1024)
        if base_toks is None:
            base_toks = kreq["tokens"]
        matched = sum(1 for a, b in zip(kreq["tokens"], base_toks) if a == b)
        out["parity"][m] = {
            "exact": kreq["tokens"] == base_toks,
            "matched": f"{matched}/{len(base_toks)}",
            "ttft_ms": kreq["ttft_ms"],
            "decode_tok_s": kreq["decode_tok_s"],
            "avg_attn_ms": kreq["avg_attn_ms"],
            "rss_mib": max(v["rss_mib"] for v in health.values()),
        }
        print(f"  [PARITY p0 {m:8s}] match={matched}/{len(base_toks)} dec={kreq['decode_tok_s']:.3f} tok/s attn={kreq['avg_attn_ms']:.2f}ms", flush=True)

    # 2. Context-depth sweep: 512, 2048, 4096, 8192
    for ctx in contexts:
        out["contexts"][str(ctx)] = {}
        for m in modes:
            steps, attns, tps = [], [], []
            last_h = None
            for rep in range(args.repeats):
                port += 20
                kb, _, health = run_kv(args.model, m, ctx, 20, None, port, max_pos=max(ctx + 64, 1024))
                steps.append(kb["med_step_ms"])
                attns.append(kb["med_attn_ms"])
                tps.append(kb["decode_tok_s"])
                last_h = health
                time.sleep(0.5)
            out["contexts"][str(ctx)][m] = {
                "med_step_ms": round(statistics.median(steps), 2),
                "med_attn_ms": round(statistics.median(attns), 2),
                "decode_tok_s_med": round(statistics.median(tps), 3),
                "decode_tok_s_min": round(min(tps), 3),
                "decode_tok_s_max": round(max(tps), 3),
                "rss_mib": max(v["rss_mib"] for v in last_h.values()),
                "max_temp_c": max(v["temp_c"] for v in last_h.values()),
            }
            c = out["contexts"][str(ctx)][m]
            print(
                f"  [ctx={ctx:4d} {m:8s}] dec={c['decode_tok_s_med']:.3f} tok/s ({c['decode_tok_s_min']:.3f}-{c['decode_tok_s_max']:.3f}) | "
                f"step={c['med_step_ms']:.1f}ms attn={c['med_attn_ms']:.1f}ms | rss={c['rss_mib']:.0f}MiB T={c['max_temp_c']:.1f}C",
                flush=True,
            )

    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"SAVED: {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
