#!/usr/bin/env python3
"""Experiment 5: TP-4 Scheduling & Batching Concurrency Sweep (1, 2, 4, 8 requests).

Compares current recommended (prefill_chunk=8, max_batch_tokens=8) against
alternatives (4/4, 8/16, 16/16) across concurrency = 1, 2, 4, 8 using the
production tp-engine binary (no modifications to production defaults).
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
     "/home/stevef/dev/littlebit.axcl/exp-bin-20261228/tp-engine-base-exp"),
    ("rpi4-4", "pi@192.168.10.4",     "192.168.10.4",
     "/home/pi/dev/littlebit.axcl/exp-bin-20261228/tp-engine-base-exp"),
    ("rpi5b",  "pi@192.168.10.2",     "192.168.10.2",
     "/home/pi/dev/littlebit.axcl/exp-bin-20261228/tp-engine-base-exp"),
    ("rpi58",  "pi@192.168.10.3",     "192.168.10.3",
     "/home/pi/dev/littlebit.axcl/exp-bin-20261228/tp-engine-base-exp"),
]


def run_sched(model_key, req_rows, max_slots, chunk, max_batch, base_port):
    spec = MODEL_SPECS[model_key]
    peers = ",".join(n[2] for n in NODES)
    pre = {n[0]: read_node_telemetry(n[1]) for n in NODES}

    req_path = f"/tmp/exp5_sched_{model_key}_s{max_slots}_c{chunk}_b{max_batch}.txt"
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
            f"--max-pos 512 --max-slots {max_slots} --prefill-chunk {chunk} "
            f"--max-batch-tokens {max_batch} --threads 4"
        )
        if r == 0:
            cmd += f" --requests {req_path}"
        procs.append((host, subprocess.Popen(SSH + [target, cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))

    rank0_out = ""
    rank_mem = {}
    for r, (host, p) in enumerate(procs):
        out, err = p.communicate(timeout=360)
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

    reqs = []
    summary = {}
    for ln in rank0_out.splitlines():
        if ln.startswith("REQ "):
            d = dict(x.split("=", 1) for x in ln.split()[1:])
            reqs.append({
                "id": int(d["id"]),
                "ttft_ms": float(d["ttft_ms"]),
                "tpot_med_ms": float(d["tpot_med_ms"]),
                "tpot_p95_ms": float(d["tpot_p95_ms"]),
                "decode_tok_s": float(d["decode_tok_s"]),
                "complete_ms": float(d["complete_ms"]),
                "tokens": [int(t) for t in d["tokens"].split(",") if t],
            })
        elif ln.startswith("SUMMARY "):
            d = dict(x.split("=", 1) for x in ln.split()[1:])
            summary = {
                "total_gen_tokens": int(d["total_gen_tokens"]),
                "wall_s": float(d["wall_s"]),
                "agg_tok_s": float(d["agg_tok_s"]),
                "total_steps": int(d["total_steps"]),
                "comm_s": float(d["comm_s"]),
            }
    return reqs, summary, health


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["7b", "14b"], required=True)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--base-port", type=int, default=23300)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    refs = json.loads(REF_JSON.read_text())["prompts"]
    # Mix of short (34-38 tok) and long (177 tok) prompts for realistic concurrency pressure
    pool = ["p0", "long", "p1", "p2", "p3", "long", "short", "p0"]

    concurrencies = [1, 2, 4, 8]
    sched_configs = [
        ("c8_b8_rec",  8,  8),
        ("c4_b4",      4,  4),
        ("c8_b16",     8, 16),
        ("c16_b16",   16, 16),
    ]

    out = {"model": args.model, "repeats": args.repeats, "results": []}
    port = args.base_port
    print(f"=== EXP5 SCHEDULING & BATCHING TP-4: {args.model.upper()} ===", flush=True)

    for conc in concurrencies:
        req_rows = [
            f"{i} 0 32 {EOS_TOKEN} " + " ".join(map(str, refs[pool[i]]["prompt_ids"]))
            for i in range(conc)
        ]
        ref_tokens = None
        for cname, chunk, max_b in sched_configs:
            aggs, ttfts, tpots, p95s = [], [], [], []
            parity_all = True
            last_h = None
            for rep in range(args.repeats):
                port += 20
                reqs, summ, health = run_sched(args.model, req_rows, max_slots=conc, chunk=chunk, max_batch=max_b, base_port=port)
                tok_map = {r["id"]: r["tokens"] for r in reqs}
                if ref_tokens is None:
                    ref_tokens = tok_map
                elif tok_map != ref_tokens:
                    parity_all = False
                aggs.append(summ["agg_tok_s"])
                ttfts.append(statistics.median([r["ttft_ms"] for r in reqs]))
                tpots.append(statistics.median([r["tpot_med_ms"] for r in reqs]))
                p95s.append(max(r["tpot_p95_ms"] for r in reqs))
                last_h = health
                time.sleep(0.5)
            row = {
                "conc": conc, "config": cname, "chunk": chunk, "max_batch": max_b,
                "agg_tok_s_med": round(statistics.median(aggs), 3),
                "med_ttft_ms": round(statistics.median(ttfts), 1),
                "med_tpot_ms": round(statistics.median(tpots), 1),
                "max_p95_tpot_ms": round(statistics.median(p95s), 1),
                "parity_exact": parity_all,
                "rss_mib": max(v["rss_mib"] for v in last_h.values()),
                "max_temp_c": max(v["temp_c"] for v in last_h.values()),
            }
            out["results"].append(row)
            print(
                f"  [conc={conc} {cname:10s}] agg={row['agg_tok_s_med']:.3f} tok/s | "
                f"med_ttft={row['med_ttft_ms']:.0f}ms med_tpot={row['med_tpot_ms']:.1f}ms max_p95={row['max_p95_tpot_ms']:.1f}ms | "
                f"parity={'EXACT' if parity_all else 'DIFF'} rss={row['rss_mib']:.0f}MiB",
                flush=True,
            )

    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"SAVED: {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
