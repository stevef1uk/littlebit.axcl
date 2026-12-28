#!/usr/bin/env python3
"""Priority #2: Combined `draft05b` Speculative Decoding + Hybrid INT4 Multi-Token Kernel.

A/B compares on 7B and 14B TP-4 (repeats=3, gen=64, prompts=p0,long):
  - baseline `tp-engine-spec-exp` (original int4_matmul_reuse) vs
  - combined `tp-engine-spec-opt-exp` (hybrid kernel: original b=1,2 + packed NEON b=3,4,5,8)
across:
  - none (K=0): confirms zero b=1 regression
  - draft05b K=2 (batch=3): production default candidate + new b=3 tile
  - draft05b K=3 (batch=4): single-tile b=4 + new b=4 tile
  - draft05b K=4 (batch=5): tests single-pass b=5 tile fixing the 4+1 cliff!
"""

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import time

from exp1_speculative_tp4_20261228 import (
    DRAFT_DIR_RANK0,
    EOS_TOKEN,
    MODEL_SPECS,
    REF_JSON,
    SSH,
    cpu_pct,
    read_node_telemetry,
)

def make_nodes(bin_name):
    return [
        ("rpi5d",  "stevef@192.168.10.6", "192.168.10.6", f"/home/stevef/dev/littlebit.axcl/exp-bin-20261228/{bin_name}"),
        ("rpi4-4", "pi@192.168.10.4",     "192.168.10.4", f"/home/pi/dev/littlebit.axcl/exp-bin-20261228/{bin_name}"),
        ("rpi5b",  "pi@192.168.10.2",     "192.168.10.2", f"/home/pi/dev/littlebit.axcl/exp-bin-20261228/{bin_name}"),
        ("rpi58",  "pi@192.168.10.3",     "192.168.10.3", f"/home/pi/dev/littlebit.axcl/exp-bin-20261228/{bin_name}"),
    ]


def run_one(nodes, model_key, mode, k, req_rows, base_port):
    spec = MODEL_SPECS[model_key]
    peers = ",".join(n[2] for n in nodes)
    pre = {n[0]: read_node_telemetry(n[1]) for n in nodes}
    req_path = f"/tmp/exp3b_{model_key}_{mode}_k{k}.txt"
    subprocess.run(SSH + [nodes[0][1], f"cat > {req_path}"], input="\n".join(req_rows) + "\n", text=True, check=True, timeout=15)

    procs = []
    for r, (host, target, ip, bpath) in enumerate(nodes):
        sdir = spec["shards"][r]
        cmd = (
            f"OMP_NUM_THREADS=4 {bpath} --rank {r} --world 4 --peers {peers} "
            f"--base-port {base_port} --shard-dir {sdir} --model-config {spec['cfg']} "
            f"--max-pos 1024 --prefill-chunk 8 --threads 4 "
            f"--spec-mode {mode} --draft-k {k} --draft-threads 2"
        )
        if r == 0:
            cmd += f" --requests {req_path}"
            if mode == "draft05b":
                cmd += f" --draft-model-dir {DRAFT_DIR_RANK0}"
        procs.append((host, subprocess.Popen(SSH + [target, cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))

    rank0_out = ""
    for r, (host, p) in enumerate(procs):
        out, err = p.communicate(timeout=300)
        if p.returncode != 0:
            raise RuntimeError(f"rank {r} ({host}) rc={p.returncode}: {err}")
        if r == 0:
            rank0_out = out.strip()
    post = {n[0]: read_node_telemetry(n[1]) for n in nodes}
    health = {
        n[0]: {
            "cpu_pct": round(cpu_pct(pre[n[0]], post[n[0]]), 1),
            "temp_c": post[n[0]]["temp_c"],
            "throttle": post[n[0]]["throttle"],
        }
        for n in nodes
    }
    parsed = {}
    for ln in rank0_out.splitlines():
        if ln.startswith("SPEC_REQ "):
            d = dict(x.split("=", 1) for x in ln.split()[1:])
            parsed[int(d["id"])] = {
                "ttft_ms": float(d["ttft_ms"]),
                "decode_tok_s": float(d["decode_tok_s"]),
                "eff_tpot_ms": float(d["eff_tpot_ms"]),
                "avg_verify_ms": float(d["avg_verify_ms"]),
                "accept_pct": float(d["accept_pct"]),
                "emit_per_pass": float(d["emit_per_pass"]),
                "tokens": [int(t) for t in d["tokens"].split(",") if t],
            }
    return parsed, health


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--base-port", type=int, default=23500)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    refs = json.loads(REF_JSON.read_text())["prompts"]
    rows = [f"{i} 0 64 {EOS_TOKEN} " + " ".join(map(str, refs[k]["prompt_ids"])) for i, k in enumerate(["p0", "long"])]
    opt_nodes = make_nodes("tp-engine-spec-opt-exp")
    port = args.base_port
    out = {"repeats": args.repeats, "models": {}}

    print("=== EXP3B: HYBRID INT4 KERNEL + SPECULATIVE DECODING (7B & 14B) ===", flush=True)
    for m in ["7b", "14b"]:
        base_exp1 = json.loads(Path(f"results/exp1_spec_{m}_20261228.json").read_text())
        base_toks = {
            0: base_exp1["configs"][0]["runs"][0]["reqs"]["0"]["tokens"],
            1: base_exp1["configs"][0]["runs"][0]["reqs"]["1"]["tokens"],
        }
        out["models"][m] = {}
        for mode, k in [("none", 0), ("draft05b", 2), ("draft05b", 3), ("draft05b", 4)]:
            p0_vals, lg_vals, v0_vals, ttft0_vals = [], [], [], []
            parity_all = True
            last_h = None
            for rep in range(args.repeats):
                port += 20
                parsed, health = run_one(opt_nodes, m, mode, k, rows, port)
                ok = (parsed[0]["tokens"] == base_toks[0] and parsed[1]["tokens"] == base_toks[1])
                if not ok:
                    parity_all = False
                p0_vals.append(parsed[0]["decode_tok_s"])
                lg_vals.append(parsed[1]["decode_tok_s"])
                v0_vals.append(parsed[0]["avg_verify_ms"])
                ttft0_vals.append(parsed[0]["ttft_ms"])
                last_h = health
                time.sleep(0.5)
            key = f"{mode}_k{k}"
            rec = {
                "p0_dec_med": round(statistics.median(p0_vals), 3),
                "p0_dec_min": round(min(p0_vals), 3),
                "p0_dec_max": round(max(p0_vals), 3),
                "long_dec_med": round(statistics.median(lg_vals), 3),
                "p0_avg_verify_ms_med": round(statistics.median(v0_vals), 1),
                "p0_ttft_ms_med": round(statistics.median(ttft0_vals), 1),
                "parity_exact": parity_all,
                "health": last_h,
            }
            out["models"][m][key] = rec
            print(
                f"  [{m:3s} {key:12s}] p0={rec['p0_dec_med']:.3f} tok/s ({rec['p0_dec_min']:.3f}-{rec['p0_dec_max']:.3f}) "
                f"ver={rec['p0_avg_verify_ms_med']:.1f}ms ttft={rec['p0_ttft_ms_med']:.0f}ms | "
                f"long={rec['long_dec_med']:.3f} tok/s | parity={'EXACT' if parity_all else 'DIFF'}",
                flush=True,
            )

    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"SAVED: {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
