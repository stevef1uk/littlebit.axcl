#!/usr/bin/env python3
"""Experiment 2: TP-4 All-Reduce Communication Overlap Benchmark (7B & 14B).

Compares baseline blocking butterfly all-reduce (chunks=1, quickack=0) against:
  - chunks=1, quickack=1
  - chunks=2, quickack=1, overlap_threads=4 and 3
  - chunks=4, quickack=1, overlap_threads=4 and 3
Verifies exact token parity and logs per-layer ar1/ar2 comm & wait ms + cluster telemetry.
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
     "/home/stevef/dev/littlebit.axcl/exp-bin-20261228/tp-engine-overlap-exp"),
    ("rpi4-4", "pi@192.168.10.4",     "192.168.10.4",
     "/home/pi/dev/littlebit.axcl/exp-bin-20261228/tp-engine-overlap-exp"),
    ("rpi5b",  "pi@192.168.10.2",     "192.168.10.2",
     "/home/pi/dev/littlebit.axcl/exp-bin-20261228/tp-engine-overlap-exp"),
    ("rpi58",  "pi@192.168.10.3",     "192.168.10.3",
     "/home/pi/dev/littlebit.axcl/exp-bin-20261228/tp-engine-overlap-exp"),
]


def run_once(model_key, chunks, quickack, ovlp_thr, req_rows, base_port):
    spec = MODEL_SPECS[model_key]
    peers = ",".join(n[2] for n in NODES)
    pre = {n[0]: read_node_telemetry(n[1]) for n in NODES}

    req_path = f"/tmp/exp2_ovlp_{model_key}_c{chunks}_q{quickack}_t{ovlp_thr}.txt"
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
            f"--max-pos 1024 --prefill-chunk 8 --threads 4 "
            f"--ar-chunks {chunks} --quickack {quickack} --overlap-threads {ovlp_thr}"
        )
        if r == 0:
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
            "avail_mib": post[n[0]]["avail_mib"],
            "rss_mib": rank_mem.get(n[0], 0.0),
            "rx_mib": round((post[n[0]]["rx_bytes"] - pre[n[0]]["rx_bytes"]) / 1048576.0, 2),
            "tx_mib": round((post[n[0]]["tx_bytes"] - pre[n[0]]["tx_bytes"]) / 1048576.0, 2),
        }
        for n in NODES
    }

    parsed = {}
    for ln in rank0_out.splitlines():
        if ln.startswith("OVLP_REQ "):
            d = dict(x.split("=", 1) for x in ln.split()[1:])
            rid = int(d["id"])
            parsed[rid] = {
                "ttft_ms": float(d["ttft_ms"]),
                "decode_ms": float(d["decode_ms"]),
                "decode_tok_s": float(d["decode_tok_s"]),
                "tpot_med_ms": float(d["tpot_med_ms"]),
                "layer_ms": float(d["layer_ms"]),
                "ar1_comm_ms": float(d["ar1_comm_ms"]),
                "ar2_comm_ms": float(d["ar2_comm_ms"]),
                "ar1_wait_ms": float(d["ar1_wait_ms"]),
                "ar2_wait_ms": float(d["ar2_wait_ms"]),
                "lm_ms": float(d["lm_ms"]),
                "tokens": [int(t) for t in d["tokens"].split(",") if t],
            }
    return parsed, health


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["7b", "14b"], required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--gen-tokens", type=int, default=48)
    ap.add_argument("--base-port", type=int, default=22500)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    refs = json.loads(REF_JSON.read_text())["prompts"]
    req_rows = [f"0 0 {args.gen_tokens} {EOS_TOKEN} " + " ".join(map(str, refs["p0"]["prompt_ids"]))]

    configs = [
        ("base_c1_q0",      1, 0, 4),
        ("base_c1_q1",      1, 1, 4),
        ("ovlp_c2_q1_t4",   2, 1, 4),
        ("ovlp_c2_q1_t3",   2, 1, 3),
        ("ovlp_c4_q1_t4",   4, 1, 4),
        ("ovlp_c4_q1_t3",   4, 1, 3),
    ]

    baseline_toks = None
    out = {"model": args.model, "repeats": args.repeats, "gen_tokens": args.gen_tokens, "configs": []}
    port = args.base_port
    print(f"=== EXP2 COMM OVERLAP TP-4: {args.model.upper()} (gen={args.gen_tokens}, repeats={args.repeats}) ===", flush=True)

    for name, c, q, t in configs:
        runs = []
        for rep in range(args.repeats):
            port += 20
            parsed, health = run_once(args.model, c, q, t, req_rows, port)
            r0 = parsed[0]
            if baseline_toks is None:
                baseline_toks = r0["tokens"]
            parity = (r0["tokens"] == baseline_toks)
            runs.append({"rep": rep, "req": r0, "health": health, "parity_ok": parity})
            print(
                f"  [{name:14s} rep={rep}] parity={'EXACT' if parity else 'DIFF'} | "
                f"dec={r0['decode_tok_s']:.3f} tok/s (med={r0['tpot_med_ms']:.1f}ms) | "
                f"layer={r0['layer_ms']:.3f}ms ar1(c={r0['ar1_comm_ms']:.3f}/w={r0['ar1_wait_ms']:.3f}) "
                f"ar2(c={r0['ar2_comm_ms']:.3f}/w={r0['ar2_wait_ms']:.3f}) | "
                f"maxT={max(v['temp_c'] for v in health.values()):.1f}C",
                flush=True,
            )
            time.sleep(0.8)
        dec_vals = [r["req"]["decode_tok_s"] for r in runs]
        lay_vals = [r["req"]["layer_ms"] for r in runs]
        arw_vals = [r["req"]["ar1_wait_ms"] + r["req"]["ar2_wait_ms"] for r in runs]
        arc_vals = [r["req"]["ar1_comm_ms"] + r["req"]["ar2_comm_ms"] for r in runs]
        out["configs"].append({
            "name": name, "chunks": c, "quickack": q, "ovlp_thr": t,
            "decode_tok_s_med": round(statistics.median(dec_vals), 3),
            "decode_tok_s_min": round(min(dec_vals), 3),
            "decode_tok_s_max": round(max(dec_vals), 3),
            "layer_ms_med": round(statistics.median(lay_vals), 3),
            "ar_comm_ms_med": round(statistics.median(arc_vals), 3),
            "ar_wait_ms_med": round(statistics.median(arw_vals), 3),
            "all_parity_exact": all(r["parity_ok"] for r in runs),
            "runs": runs,
        })

    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"SAVED: {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
