#!/usr/bin/env python3
"""Combined 3-Optimisation Production Benchmark (5-row ablation matrix for 7B & 14B):
  1. orig_baseline         : Original INT4 + FP16 KV + K=0
  2. hybrid_int4_only      : Exact Hybrid INT4 + FP16 KV + K=0
  3. hybrid_plus_spec      : Exact Hybrid INT4 + FP16 KV + draft05b (7B: K=4, 14B: K=3)
  4. hybrid_plus_q8gqa     : Exact Hybrid INT4 + Q8 GQA KV + K=0
  5. all_three_combined    : Exact Hybrid INT4 + Q8 GQA KV + draft05b (7B: K=4, 14B: K=3)

Reports for both 7B and 14B (repeats=2):
  - Single-request throughput (p0, 64 gen tok) & TTFT
  - Four-request aggregate throughput (p0..p3, 32 gen tok each)
  - 8K-context decode throughput & attention latency (ctx=8192)
  - Peak RSS per node, CPU%, temp, throttling, network RX/TX MiB
  - Exact token parity vs orig_baseline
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


def run_comb(bin_name, model_key, kv_mode, draft_k, max_slots, max_pos, base_port, req_rows=None, bench_ctx=0):
    nodes = make_nodes(bin_name)
    spec = MODEL_SPECS[model_key]
    peers = ",".join(n[2] for n in nodes)
    pre = {n[0]: read_node_telemetry(n[1]) for n in nodes}

    req_path = ""
    if req_rows:
        req_path = f"/tmp/comb_{model_key}_{kv_mode}_k{draft_k}_s{max_slots}.txt"
        subprocess.run(SSH + [nodes[0][1], f"cat > {req_path}"], input="\n".join(req_rows) + "\n", text=True, check=True, timeout=15)

    procs = []
    for r, (host, target, ip, bpath) in enumerate(nodes):
        sdir = spec["shards"][r]
        cmd = (
            f"OMP_NUM_THREADS=4 {bpath} --rank {r} --world 4 --peers {peers} "
            f"--base-port {base_port} --shard-dir {sdir} --model-config {spec['cfg']} "
            f"--max-pos {max_pos} --max-slots {max_slots} --prefill-chunk 8 --max-batch-tokens 8 --threads 4 "
            f"--kv-mode {kv_mode} --draft-k {draft_k} --draft-threads 2 --bench-ctx {bench_ctx} --gen-tokens 20"
        )
        if req_path:
            cmd += f" --requests {req_path}"
        if r == 0 and draft_k > 0 and req_path:
            cmd += f" --draft-model-dir {DRAFT_DIR_RANK0}"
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

    post = {n[0]: read_node_telemetry(n[1]) for n in nodes}
    health = {
        n[0]: {
            "cpu_pct": round(cpu_pct(pre[n[0]], post[n[0]]), 1),
            "temp_c": post[n[0]]["temp_c"],
            "throttle": post[n[0]]["throttle"],
            "rss_mib": rank_mem.get(n[0], 0.0),
            "rx_mib": round((post[n[0]]["rx_bytes"] - pre[n[0]]["rx_bytes"]) / 1048576.0, 2),
            "tx_mib": round((post[n[0]]["tx_bytes"] - pre[n[0]]["tx_bytes"]) / 1048576.0, 2),
        }
        for n in nodes
    }

    reqs, summ, ctx_res = {}, {}, {}
    for ln in rank0_out.splitlines():
        if ln.startswith("COMB_REQ "):
            d = dict(x.split("=", 1) for x in ln.split()[1:])
            reqs[int(d["id"])] = {
                "ttft_ms": float(d["ttft_ms"]),
                "decode_tok_s": float(d["decode_tok_s"]),
                "tokens": [int(t) for t in d["tokens"].split(",") if t],
            }
        elif ln.startswith("COMB_SUMMARY "):
            d = dict(x.split("=", 1) for x in ln.split()[1:])
            summ = {"agg_tok_s": float(d["agg_tok_s"]), "avg_attn_ms": float(d["avg_attn_ms"]), "wall_s": float(d["wall_s"])}
        elif ln.startswith("COMB_CTX "):
            d = dict(x.split("=", 1) for x in ln.split()[1:])
            ctx_res = {"med_step_ms": float(d["med_step_ms"]), "med_attn_ms": float(d["med_attn_ms"]), "decode_tok_s": float(d["decode_tok_s"])}
    return reqs, summ, ctx_res, health


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--base-port", type=int, default=26000)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    refs = json.loads(REF_JSON.read_text())["prompts"]
    def row(rid, gen_toks, key):
        return f"{rid} 0 {gen_toks} {EOS_TOKEN} " + " ".join(map(str, refs[key]["prompt_ids"]))

    port = args.base_port
    out = {"repeats": args.repeats, "models": {}}

    print("=== COMBINED 3-OPT PRODUCTION BENCHMARK (7B & 14B) ===", flush=True)
    for m, win_k in [("7b", 4), ("14b", 3)]:
        out["models"][m] = []
        matrix = [
            ("orig_baseline",       "tp-engine-combined-orig", "f16_base", 0),
            ("hybrid_int4_only",    "tp-engine-combined-opt",  "f16_base", 0),
            ("hybrid_plus_spec",    "tp-engine-combined-opt",  "f16_base", win_k),
            ("hybrid_plus_q8gqa",   "tp-engine-combined-opt",  "q8_gqa",   0),
            ("all_three_combined",  "tp-engine-combined-opt",  "q8_gqa",   win_k),
        ]
        base_1req_toks = None
        base_4req_toks = None

        for label, bname, kv, dk in matrix:
            # 1. Single-request p0 (64 gen tok)
            s_dec, s_ttft, s_rss, s_cpu, s_net = [], [], [], [], []
            p1_ok = True
            for _ in range(args.repeats):
                port += 20
                reqs, summ, _, h = run_comb(bname, m, kv, dk, 1, 1024, port, req_rows=[row(0, 64, "p0")])
                if base_1req_toks is None:
                    base_1req_toks = reqs[0]["tokens"]
                elif reqs[0]["tokens"] != base_1req_toks:
                    p1_ok = False
                s_dec.append(reqs[0]["decode_tok_s"])
                s_ttft.append(reqs[0]["ttft_ms"])
                s_rss.append(max(v["rss_mib"] for v in h.values()))
                s_cpu.append(h["rpi5d"]["cpu_pct"])
                s_net.append(h["rpi5d"]["rx_mib"] + h["rpi5d"]["tx_mib"])
                time.sleep(0.5)

            # 2. Four-request concurrent (p0..p3, 32 gen tok each)
            c4_agg, c4_rss = [], []
            p4_ok = True
            r4 = [row(i, 32, k) for i, k in enumerate(["p0", "p1", "p2", "p3"])]
            for _ in range(args.repeats):
                port += 20
                reqs, summ, _, h = run_comb(bname, m, kv, dk, 4, 1024, port, req_rows=r4)
                tmap = {i: reqs[i]["tokens"] for i in range(4)}
                if base_4req_toks is None:
                    base_4req_toks = tmap
                elif tmap != base_4req_toks:
                    p4_ok = False
                c4_agg.append(summ["agg_tok_s"])
                c4_rss.append(max(v["rss_mib"] for v in h.values()))
                time.sleep(0.5)

            # 3. 8K-context decode throughput
            k8_dec, k8_attn, k8_rss, k8_temp = [], [], [], []
            for _ in range(args.repeats):
                port += 20
                _, _, cres, h = run_comb(bname, m, kv, 0, 1, 8256, port, bench_ctx=8192)
                k8_dec.append(cres["decode_tok_s"])
                k8_attn.append(cres["med_attn_ms"])
                k8_rss.append(max(v["rss_mib"] for v in h.values()))
                k8_temp.append(max(v["temp_c"] for v in h.values()))
                time.sleep(0.5)

            rec = {
                "config": label, "kv": kv, "draft_k": dk,
                "single_dec_tok_s": round(statistics.median(s_dec), 3),
                "single_ttft_ms": round(statistics.median(s_ttft), 1),
                "conc4_agg_tok_s": round(statistics.median(c4_agg), 3),
                "ctx8k_dec_tok_s": round(statistics.median(k8_dec), 3),
                "ctx8k_attn_ms": round(statistics.median(k8_attn), 1),
                "peak_rss_mib": round(max(max(s_rss), max(c4_rss), max(k8_rss)), 1),
                "rpi5d_cpu_pct": round(statistics.median(s_cpu), 1),
                "rpi5d_net_mib": round(statistics.median(s_net), 2),
                "max_temp_c": round(max(k8_temp), 1),
                "parity_1req": p1_ok,
                "parity_4req": p4_ok,
            }
            out["models"][m].append(rec)
            print(
                f"  [{m:3s} {label:20s}] 1req={rec['single_dec_tok_s']:.3f} tok/s (ttft={rec['single_ttft_ms']:.0f}ms) | "
                f"4req={rec['conc4_agg_tok_s']:.3f} tok/s | 8K={rec['ctx8k_dec_tok_s']:.3f} tok/s (attn={rec['ctx8k_attn_ms']:.1f}ms) | "
                f"rss={rec['peak_rss_mib']:.0f}MiB net={rec['rpi5d_net_mib']:.1f}MiB | "
                f"parity={'EXACT' if (p1_ok and p4_ok) else f'1r={p1_ok},4r={p4_ok}'}",
                flush=True,
            )

    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
