#!/usr/bin/env python3
"""Experiment 3: INT4 Multi-Token NEON Kernel Benchmark (Microbench + End-to-End TP-4).

Part A: Isolated kernel microbenchmark on rpi58 (Cortex-A76, threads=4, reps=7)
        for batch = 1, 2, 4, 8 across 7B and 14B TP-4 shapes.
Part B: Complete end-to-end TP-4 inference (7B & 14B, repeats=3) comparing
        baseline `tp-engine` vs `tp-engine-opt-exp` on:
          - 1req_p0 (short prefill + batch=1 decode)
          - 1req_long (177-tok prefill at batch=8 + batch=1 decode)
          - 4req_cb_b4 (4 concurrent requests, batch=4 decode + batch=8 prefill)
"""

import argparse
import csv
import io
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

BASE_NODES = [
    ("rpi5d",  "stevef@192.168.10.6", "192.168.10.6", "/home/stevef/dev/littlebit.axcl/exp-bin-20261228/tp-engine-base-exp"),
    ("rpi4-4", "pi@192.168.10.4",     "192.168.10.4", "/home/pi/dev/littlebit.axcl/exp-bin-20261228/tp-engine-base-exp"),
    ("rpi5b",  "pi@192.168.10.2",     "192.168.10.2", "/home/pi/dev/littlebit.axcl/exp-bin-20261228/tp-engine-base-exp"),
    ("rpi58",  "pi@192.168.10.3",     "192.168.10.3", "/home/pi/dev/littlebit.axcl/exp-bin-20261228/tp-engine-base-exp"),
]

OPT_NODES = [
    ("rpi5d",  "stevef@192.168.10.6", "192.168.10.6", "/home/stevef/dev/littlebit.axcl/exp-bin-20261228/tp-engine-opt-exp"),
    ("rpi4-4", "pi@192.168.10.4",     "192.168.10.4", "/home/pi/dev/littlebit.axcl/exp-bin-20261228/tp-engine-opt-exp"),
    ("rpi5b",  "pi@192.168.10.2",     "192.168.10.2", "/home/pi/dev/littlebit.axcl/exp-bin-20261228/tp-engine-opt-exp"),
    ("rpi58",  "pi@192.168.10.3",     "192.168.10.3", "/home/pi/dev/littlebit.axcl/exp-bin-20261228/tp-engine-opt-exp"),
]


def run_microbench():
    print("=== EXP3 PART A: KERNEL MICROBENCHMARK (rpi58, threads=4, reps=7) ===", flush=True)
    out_base = subprocess.check_output(
        SSH + ["pi@192.168.10.3", "OMP_NUM_THREADS=4 ~/dev/littlebit.axcl/exp-bin-20261228/bench-int4-base --threads 4 --reps 7 --label base"],
        text=True, timeout=120,
    )
    out_opt = subprocess.check_output(
        SSH + ["pi@192.168.10.3", "OMP_NUM_THREADS=4 ~/dev/littlebit.axcl/exp-bin-20261228/bench-int4-opt --threads 4 --reps 7 --label opt"],
        text=True, timeout=120,
    )
    rows_b = {(r["shape"], int(r["batch"])): r for r in csv.DictReader(io.StringIO(out_base))}
    rows_o = {(r["shape"], int(r["batch"])): r for r in csv.DictReader(io.StringIO(out_opt))}
    summary = []
    for (shape, batch), rb in rows_b.items():
        ro = rows_o[(shape, batch)]
        mb, mo = float(rb["med_ms"]), float(ro["med_ms"])
        sp = mb / mo if mo > 0 else 0.0
        ck_diff = abs(float(rb["checksum"]) - float(ro["checksum"]))
        rec = {
            "shape": shape, "batch": batch, "weight_mib": float(rb["weight_mib"]),
            "base_ms": mb, "opt_ms": mo, "speedup": round(sp, 3),
            "base_gbps": float(rb["bw_gbps"]), "opt_gbps": float(ro["bw_gbps"]),
            "checksum_diff": round(ck_diff, 6),
        }
        summary.append(rec)
        print(
            f"  {shape:16s} b={batch} | base={mb:6.3f}ms ({rec['base_gbps']:5.2f} GB/s) -> "
            f"opt={mo:6.3f}ms ({rec['opt_gbps']:5.2f} GB/s) | {sp:.3f}x | ck_diff={ck_diff:.2e}",
            flush=True,
        )
    return summary


def run_e2e_once(nodes, model_key, req_rows, max_slots, base_port):
    spec = MODEL_SPECS[model_key]
    peers = ",".join(n[2] for n in nodes)
    pre = {n[0]: read_node_telemetry(n[1]) for n in nodes}
    req_path = f"/tmp/exp3_e2e_{model_key}_s{max_slots}.txt"
    subprocess.run(SSH + [nodes[0][1], f"cat > {req_path}"], input="\n".join(req_rows) + "\n", text=True, check=True, timeout=15)

    procs = []
    for r, (host, target, ip, bpath) in enumerate(nodes):
        sdir = spec["shards"][r]
        cmd = (
            f"OMP_NUM_THREADS=4 {bpath} --rank {r} --world 4 --peers {peers} "
            f"--base-port {base_port} --shard-dir {sdir} --model-config {spec['cfg']} "
            f"--max-pos 512 --max-slots {max_slots} --prefill-chunk 8 --max-batch-tokens 8 --threads 4"
        )
        if r == 0:
            cmd += f" --requests {req_path}"
        procs.append((host, subprocess.Popen(SSH + [target, cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))

    rank0_out = ""
    for r, (host, p) in enumerate(procs):
        out, err = p.communicate(timeout=300)
        if p.returncode != 0:
            raise RuntimeError(f"rank {r} ({host}) rc={p.returncode}: {err}")
        if r == 0:
            rank0_out = out.strip()
    post = {n[0]: read_node_telemetry(n[1]) for n in nodes}

    reqs, summ = {}, {}
    for ln in rank0_out.splitlines():
        if ln.startswith("REQ "):
            d = dict(x.split("=", 1) for x in ln.split()[1:])
            reqs[int(d["id"])] = {
                "ttft_ms": float(d["ttft_ms"]),
                "tpot_med_ms": float(d["tpot_med_ms"]),
                "decode_tok_s": float(d["decode_tok_s"]),
                "tokens": [int(t) for t in d["tokens"].split(",") if t],
            }
        elif ln.startswith("SUMMARY "):
            d = dict(x.split("=", 1) for x in ln.split()[1:])
            summ = {"wall_s": float(d["wall_s"]), "agg_tok_s": float(d["agg_tok_s"])}
    return reqs, summ, {n[0]: post[n[0]]["temp_c"] for n in nodes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--base-port", type=int, default=23100)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    out = {"microbench": run_microbench(), "e2e": {}}
    refs = json.loads(REF_JSON.read_text())["prompts"]
    port = args.base_port

    def row(rid, key):
        return f"{rid} 0 32 {EOS_TOKEN} " + " ".join(map(str, refs[key]["prompt_ids"]))

    scenarios = [
        ("1req_p0",    [row(0, "p0")], 1),
        ("1req_long",  [row(0, "long")], 1),
        ("4req_cb_b4", [row(0, "p0"), row(1, "p1"), row(2, "p2"), row(3, "p3")], 4),
    ]

    print("\n=== EXP3 PART B: END-TO-END TP-4 COMPARISON (7B & 14B) ===", flush=True)
    for model_key in ["7b", "14b"]:
        out["e2e"][model_key] = {}
        for sname, rrows, slots in scenarios:
            res = {}
            base_toks = None
            for variant, nodes in [("base", BASE_NODES), ("opt", OPT_NODES)]:
                aggs, ttfts, decs = [], [], []
                parity = True
                for rep in range(args.repeats):
                    port += 20
                    reqs, summ, temps = run_e2e_once(nodes, model_key, rrows, slots, port)
                    tmap = {k: v["tokens"] for k, v in reqs.items()}
                    if base_toks is None:
                        base_toks = tmap
                    elif tmap != base_toks:
                        parity = False
                    aggs.append(summ["agg_tok_s"])
                    ttfts.append(statistics.median([v["ttft_ms"] for v in reqs.values()]))
                    decs.append(statistics.median([v["decode_tok_s"] for v in reqs.values()]))
                    time.sleep(0.5)
                res[variant] = {
                    "agg_tok_s_med": round(statistics.median(aggs), 3),
                    "ttft_ms_med": round(statistics.median(ttfts), 1),
                    "decode_tok_s_med": round(statistics.median(decs), 3),
                    "parity_exact": parity,
                }
            sp_agg = res["opt"]["agg_tok_s_med"] / res["base"]["agg_tok_s_med"]
            sp_ttft = res["base"]["ttft_ms_med"] / res["opt"]["ttft_ms_med"]
            res["speedup_agg"] = round(sp_agg, 3)
            res["speedup_ttft"] = round(sp_ttft, 3)
            out["e2e"][model_key][sname] = res
            print(
                f"  [{model_key:3s} {sname:10s}] agg: {res['base']['agg_tok_s_med']:.3f} -> {res['opt']['agg_tok_s_med']:.3f} ({sp_agg:.3f}x) | "
                f"ttft: {res['base']['ttft_ms_med']:.0f}ms -> {res['opt']['ttft_ms_med']:.0f}ms ({sp_ttft:.3f}x) | "
                f"dec: {res['base']['decode_tok_s_med']:.3f} -> {res['opt']['decode_tok_s_med']:.3f} | parity={'EXACT' if res['opt']['parity_exact'] else 'DIFF'}",
                flush=True,
            )

    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"SAVED: {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
