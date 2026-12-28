#!/usr/bin/env python3
"""Experiment 1: Controlled A/B Speculative Decoding Benchmark on 4-Pi TP-4.

Compares ordinary greedy TP-4 decode (none, K=0) against:
  - Prompt-lookup / N-gram drafting (K=2, 4, 8)
  - Native CPU 0.5B INT4 draft model on rank 0 (K=2, 4, 8)

Verifies exact token-ID parity against baseline on every run, runs repeated
trials (default 3) to report medians and min-max variability, and logs per-node
CPU%, temp, throttling, RAM, RSS, and network RX/TX bytes.
"""

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]
REF_JSON = Path("/home/stevef/dev/littlebit.axcl/results/cpu14b_omen_reference_20261213.json")
EOS_TOKEN = 151645

MODEL_SPECS = {
    "7b": {
        "cfg": "qwen2_5_coder_7b",
        "shards": [
            "/home/stevef/dev/littlebit.axcl/models/cpu_qwen7b_tp4_20261213/rank_0",
            "/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp4_r1_20261213",
            "/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp4_r2_20261213",
            "/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp4_r3_20261213",
        ],
    },
    "14b": {
        "cfg": "qwen2_5_coder_14b",
        "shards": [
            "/home/stevef/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r0_20261213",
            "/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r1_20261213",
            "/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r2_20261213",
            "/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r3_20261213",
        ],
    },
    "32b": {
        "cfg": "qwen2_5_coder_32b",
        "shards": [
            "/home/stevef/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r0_20261213",
            "/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r1_20261213",
            "/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r2_20261213",
            "/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r3_20261213",
        ],
    },
}

NODES = [
    ("rpi5d",  "stevef@192.168.10.6", "192.168.10.6",
     "/home/stevef/dev/littlebit.axcl/exp-bin-20261228/tp-engine-spec-exp"),
    ("rpi4-4", "pi@192.168.10.4",     "192.168.10.4",
     "/home/pi/dev/littlebit.axcl/exp-bin-20261228/tp-engine-spec-exp"),
    ("rpi5b",  "pi@192.168.10.2",     "192.168.10.2",
     "/home/pi/dev/littlebit.axcl/exp-bin-20261228/tp-engine-spec-exp"),
    ("rpi58",  "pi@192.168.10.3",     "192.168.10.3",
     "/home/pi/dev/littlebit.axcl/exp-bin-20261228/tp-engine-spec-exp"),
]

DRAFT_DIR_RANK0 = "/home/stevef/dev/littlebit.axcl/models/cpu_draft_05b_int4"


def read_node_telemetry(target):
    cmd = (
        "head -n 1 /proc/stat; "
        "vcgencmd measure_temp 2>/dev/null || echo temp=0.0\\'C; "
        "vcgencmd get_throttled 2>/dev/null || echo throttled=0x0; "
        "awk '/MemAvailable:/{a=$2} /SwapTotal:/{st=$2} /SwapFree:/{sf=$2} "
        "END{print a, st-sf}' /proc/meminfo; "
        "awk 'NR>2 {gsub(\":\",\" \"); if($1!=\"lo\"){rx+=$2; tx+=$10}} END{printf \"%.0f %.0f\\n\", rx+0, tx+0}' /proc/net/dev"
    )
    out = subprocess.check_output(SSH + [target, cmd], text=True, timeout=15).strip().splitlines()
    parts = [int(x) for x in out[0].split()[1:]]
    idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
    total = sum(parts)
    temp_c = float(out[1].split("=")[1].split("'")[0])
    throttle = out[2].split("=")[1].strip()
    avail_kib, swap_kib = [int(x) for x in out[3].split()]
    rx_b, tx_b = [int(x) for x in out[4].split()]
    return {
        "cpu_idle": idle,
        "cpu_total": total,
        "temp_c": temp_c,
        "throttle": throttle,
        "avail_mib": avail_kib // 1024,
        "swap_kib": swap_kib,
        "rx_bytes": rx_b,
        "tx_bytes": tx_b,
    }


def cpu_pct(pre, post):
    dt = post["cpu_total"] - pre["cpu_total"]
    di = post["cpu_idle"] - pre["cpu_idle"]
    return 100.0 * (1.0 - di / dt) if dt > 0 else 0.0


def run_single(model_key, mode, draft_k, req_rows, base_port, draft_threads=2, max_pos=1024):
    spec = MODEL_SPECS[model_key]
    peers = ",".join(n[2] for n in NODES)
    pre = {n[0]: read_node_telemetry(n[1]) for n in NODES}

    req_path = f"/tmp/exp1_spec_{model_key}_{mode}_k{draft_k}.txt"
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
            f"--spec-mode {mode} --draft-k {draft_k} --draft-threads {draft_threads}"
        )
        if r == 0:
            cmd += f" --requests {req_path}"
            if mode == "draft05b":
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

    post = {n[0]: read_node_telemetry(n[1]) for n in NODES}
    health = {}
    for n in NODES:
        h = n[0]
        health[h] = {
            "cpu_pct": round(cpu_pct(pre[h], post[h]), 1),
            "temp_c": post[h]["temp_c"],
            "throttle": post[h]["throttle"],
            "avail_mib": post[h]["avail_mib"],
            "rss_mib": rank_mem.get(h, 0.0),
            "rx_mib": round((post[h]["rx_bytes"] - pre[h]["rx_bytes"]) / 1048576.0, 2),
            "tx_mib": round((post[h]["tx_bytes"] - pre[h]["tx_bytes"]) / 1048576.0, 2),
        }

    reqs_parsed = {}
    for ln in rank0_out.splitlines():
        if ln.startswith("SPEC_REQ "):
            d = dict(x.split("=", 1) for x in ln.split()[1:])
            rid = int(d["id"])
            reqs_parsed[rid] = {
                "gen_len": int(d["gen_len"]),
                "ttft_ms": float(d["ttft_ms"]),
                "draft_prefill_ms": float(d["draft_prefill_ms"]),
                "decode_ms": float(d["decode_ms"]),
                "complete_ms": float(d["complete_ms"]),
                "decode_tok_s": float(d["decode_tok_s"]),
                "eff_tpot_ms": float(d["eff_tpot_ms"]),
                "passes": int(d["passes"]),
                "proposed": int(d["proposed"]),
                "accepted": int(d["accepted"]),
                "accept_pct": float(d["accept_pct"]),
                "acc_per_pass": float(d["acc_per_pass"]),
                "emit_per_pass": float(d["emit_per_pass"]),
                "draft_ms": float(d["draft_ms"]),
                "verify_ms": float(d["verify_ms"]),
                "avg_verify_ms": float(d["avg_verify_ms"]),
                "comm_ms": float(d["comm_ms"]),
                "lm_ms": float(d["lm_ms"]),
                "tokens": [int(t) for t in d["tokens"].split(",") if t],
            }
    return reqs_parsed, health, rank0_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["7b", "14b", "32b"], required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--gen-tokens", type=int, default=64)
    ap.add_argument("--prompts", default="p0,long")
    ap.add_argument("--base-port", type=int, default=22100)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    refs = json.loads(REF_JSON.read_text())["prompts"]
    pkeys = [p.strip() for p in args.prompts.split(",") if p.strip()]
    req_rows = [
        f"{i} 0 {args.gen_tokens} {EOS_TOKEN} " + " ".join(map(str, refs[k]["prompt_ids"]))
        for i, k in enumerate(pkeys)
    ]

    configs = [
        ("none", 0),
        ("ngram", 2),
        ("ngram", 4),
        ("ngram", 8),
        ("draft05b", 2),
        ("draft05b", 4),
        ("draft05b", 8),
    ]

    baseline_tokens = {}
    results = {"model": args.model, "prompts": pkeys, "gen_tokens": args.gen_tokens, "repeats": args.repeats, "configs": []}
    port = args.base_port

    print(f"=== EXP1 SPECULATIVE TP-4 BENCHMARK: {args.model.upper()} (prompts={pkeys}, gen={args.gen_tokens}, repeats={args.repeats}) ===", flush=True)

    for mode, k in configs:
        runs = []
        for rep in range(args.repeats):
            port += 20
            parsed, health, raw = run_single(args.model, mode, k, req_rows, port)
            parity_ok = True
            for rid, pk in enumerate(pkeys):
                toks = parsed[rid]["tokens"]
                if mode == "none" and rep == 0:
                    baseline_tokens[rid] = toks
                else:
                    if toks != baseline_tokens[rid]:
                        parity_ok = False
                        print(f"  [PARITY MISMATCH] {mode} k={k} rep={rep} prompt={pk}", flush=True)
            runs.append({"rep": rep, "reqs": parsed, "health": health, "parity_ok": parity_ok})
            # Brief cooldown & summary print
            p0 = parsed[0]
            p_last = parsed[len(pkeys) - 1]
            print(
                f"  [{args.model} {mode:8s} k={k} rep={rep}] parity={'EXACT' if parity_ok else 'DIFF'} | "
                f"{pkeys[0]}: dec={p0['decode_tok_s']:.3f} tok/s (tpot={p0['eff_tpot_ms']:.1f}ms acc={p0['accept_pct']:.1f}% emit/p={p0['emit_per_pass']:.2f} draft={p0['draft_ms']:.0f}ms ver={p0['avg_verify_ms']:.1f}ms) | "
                f"{pkeys[-1]}: dec={p_last['decode_tok_s']:.3f} tok/s (acc={p_last['accept_pct']:.1f}% emit/p={p_last['emit_per_pass']:.2f}) | "
                f"maxT={max(v['temp_c'] for v in health.values()):.1f}C thr={set(v['throttle'] for v in health.values())}",
                flush=True,
            )
            time.sleep(1.0)

        # Aggregate medians across repeats per prompt
        summary = {}
        for rid, pk in enumerate(pkeys):
            dec_vals = [r["reqs"][rid]["decode_tok_s"] for r in runs]
            tpot_vals = [r["reqs"][rid]["eff_tpot_ms"] for r in runs]
            ttft_vals = [r["reqs"][rid]["ttft_ms"] for r in runs]
            ver_vals = [r["reqs"][rid]["avg_verify_ms"] for r in runs]
            draft_vals = [r["reqs"][rid]["draft_ms"] for r in runs]
            summary[pk] = {
                "decode_tok_s_med": round(statistics.median(dec_vals), 3),
                "decode_tok_s_min": round(min(dec_vals), 3),
                "decode_tok_s_max": round(max(dec_vals), 3),
                "eff_tpot_ms_med": round(statistics.median(tpot_vals), 2),
                "ttft_ms_med": round(statistics.median(ttft_vals), 1),
                "accept_pct": runs[0]["reqs"][rid]["accept_pct"],
                "acc_per_pass": runs[0]["reqs"][rid]["acc_per_pass"],
                "emit_per_pass": runs[0]["reqs"][rid]["emit_per_pass"],
                "avg_verify_ms_med": round(statistics.median(ver_vals), 1),
                "draft_ms_med": round(statistics.median(draft_vals), 1),
                "all_parity_exact": all(r["parity_ok"] for r in runs),
            }
        results["configs"].append({"mode": mode, "k": k, "summary": summary, "runs": runs})

    Path(args.out_json).write_text(json.dumps(results, indent=2))
    print(f"\nSAVED: {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
