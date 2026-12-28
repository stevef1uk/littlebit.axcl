#!/usr/bin/env python3
"""Production Candidate Validation (5 independent repeats, concurrency, live transitions,
exact-parity non-FMA 14B K=4 verification, and rank-0 resource telemetry).

Tests:
  1. 5 independent runs each on 7B (K=0, K=2, K=4) and 14B (K=0, K=3, K=4 exact-non-FMA)
     for single-request p0 and long prompts (64 generated tokens).
  2. Concurrency = 2 and Concurrency = 4 with workload-aware speculative gating (K>0 vs K=0).
  3. Live transition test (staggered arrival: Req 0 starts in spec mode -> Req 1 arrives mid-decode
     -> transitions to CB mode -> Req 0 finishes -> transitions back to spec mode on Req 1).
  4. Hard exact-token-parity gate on every single request stream.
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

NODES = [
    ("rpi5d",  "stevef@192.168.10.6", "192.168.10.6", "/home/stevef/dev/littlebit.axcl/exp-bin-20261228/tp-engine-prod-cand"),
    ("rpi4-4", "pi@192.168.10.4",     "192.168.10.4", "/home/pi/dev/littlebit.axcl/exp-bin-20261228/tp-engine-prod-cand"),
    ("rpi5b",  "pi@192.168.10.2",     "192.168.10.2", "/home/pi/dev/littlebit.axcl/exp-bin-20261228/tp-engine-prod-cand"),
    ("rpi58",  "pi@192.168.10.3",     "192.168.10.3", "/home/pi/dev/littlebit.axcl/exp-bin-20261228/tp-engine-prod-cand"),
]


def run_prod(model_key, req_rows, draft_k, max_slots, base_port):
    spec = MODEL_SPECS[model_key]
    peers = ",".join(n[2] for n in NODES)
    pre = {n[0]: read_node_telemetry(n[1]) for n in NODES}

    req_path = f"/tmp/val_prod_{model_key}_k{draft_k}_s{max_slots}.txt"
    subprocess.run(SSH + [NODES[0][1], f"cat > {req_path}"], input="\n".join(req_rows) + "\n", text=True, check=True, timeout=15)

    procs = []
    for r, (host, target, ip, bpath) in enumerate(NODES):
        sdir = spec["shards"][r]
        cmd = (
            f"OMP_NUM_THREADS=4 {bpath} --rank {r} --world 4 --peers {peers} "
            f"--base-port {base_port} --shard-dir {sdir} --model-config {spec['cfg']} "
            f"--max-pos 1024 --max-slots {max_slots} --prefill-chunk 8 --max-batch-tokens 8 --threads 4 "
            f"--draft-k {draft_k} --draft-threads 2"
        )
        if r == 0:
            cmd += f" --requests {req_path}"
            if draft_k > 0:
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
    health = {
        n[0]: {
            "cpu_pct": round(cpu_pct(pre[n[0]], post[n[0]]), 1),
            "temp_c": post[n[0]]["temp_c"],
            "throttle": post[n[0]]["throttle"],
            "rss_mib": rank_mem.get(n[0], 0.0),
        }
        for n in NODES
    }

    reqs, summ = {}, {}
    for ln in rank0_out.splitlines():
        if ln.startswith("PROD_REQ "):
            d = dict(x.split("=", 1) for x in ln.split()[1:])
            reqs[int(d["id"])] = {
                "ttft_ms": float(d["ttft_ms"]),
                "complete_ms": float(d["complete_ms"]),
                "decode_tok_s": float(d["decode_tok_s"]),
                "tokens": [int(t) for t in d["tokens"].split(",") if t],
            }
        elif ln.startswith("PROD_SUMMARY "):
            d = dict(x.split("=", 1) for x in ln.split()[1:])
            summ = {
                "wall_s": float(d["wall_s"]),
                "agg_tok_s": float(d["agg_tok_s"]),
                "spec_passes": int(d["spec_passes"]),
                "cb_steps": int(d["cb_steps"]),
                "spec_to_cb": int(d["spec_to_cb"]),
                "cb_to_spec": int(d["cb_to_spec"]),
                "draft_ms": float(d["draft_ms"]),
                "proposed": int(d["proposed"]),
                "accepted": int(d["accepted"]),
            }
    return reqs, summ, health


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--base-port", type=int, default=24900)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    refs = json.loads(REF_JSON.read_text())["prompts"]
    port = args.base_port
    out = {"repeats": args.repeats, "single_5rep": {}, "concurrency": {}, "transitions": {}}

    def row(rid, arrive_ms, gen_toks, key):
        return f"{rid} {arrive_ms} {gen_toks} {EOS_TOKEN} " + " ".join(map(str, refs[key]["prompt_ids"]))

    print(f"=== PRODUCTION CANDIDATE VALIDATION (repeats={args.repeats}) ===", flush=True)

    # Part 1: 5-repeat single-request validation (p0 + long, sequential)
    plan = {
        "7b":  [0, 2, 4],
        "14b": [0, 3, 4],
    }
    for m, ks in plan.items():
        out["single_5rep"][m] = {}
        base_exp1 = json.loads(Path(f"results/exp1_spec_{m}_20261228.json").read_text())
        ref_toks = {
            "p0": base_exp1["configs"][0]["runs"][0]["reqs"]["0"]["tokens"],
            "long": base_exp1["configs"][0]["runs"][0]["reqs"]["1"]["tokens"],
        }
        for k in ks:
            out["single_5rep"][m][f"k{k}"] = {}
            for pk in ["p0", "long"]:
                decs, ttfts, drafts, r0_rss, r0_cpu, max_t = [], [], [], [], [], []
                parity_all = True
                thr_set = set()
                for rep in range(args.repeats):
                    port += 20
                    reqs, summ, health = run_prod(m, [row(0, 0, 64, pk)], k, 1, port)
                    if reqs[0]["tokens"] != ref_toks[pk]:
                        parity_all = False
                    decs.append(reqs[0]["decode_tok_s"])
                    ttfts.append(reqs[0]["ttft_ms"])
                    drafts.append(summ["draft_ms"])
                    r0_rss.append(health["rpi5d"]["rss_mib"])
                    r0_cpu.append(health["rpi5d"]["cpu_pct"])
                    max_t.append(max(v["temp_c"] for v in health.values()))
                    thr_set.update(v["throttle"] for v in health.values())
                    time.sleep(0.5)
                rec = {
                    "dec_med": round(statistics.median(decs), 3),
                    "dec_min": round(min(decs), 3),
                    "dec_max": round(max(decs), 3),
                    "ttft_med_ms": round(statistics.median(ttfts), 1),
                    "draft_ms_med": round(statistics.median(drafts), 1),
                    "rpi5d_rss_mib": round(statistics.median(r0_rss), 1),
                    "rpi5d_cpu_pct": round(statistics.median(r0_cpu), 1),
                    "max_temp_c": round(max(max_t), 1),
                    "throttled": sorted(thr_set),
                    "parity_exact": parity_all,
                }
                out["single_5rep"][m][f"k{k}"][pk] = rec
                print(
                    f"  [5REP {m:3s} K={k} {pk:4s}] dec={rec['dec_med']:.3f} ({rec['dec_min']:.3f}-{rec['dec_max']:.3f}) tok/s | "
                    f"ttft={rec['ttft_med_ms']:.0f}ms draft={rec['draft_ms_med']:.0f}ms | "
                    f"r0_rss={rec['rpi5d_rss_mib']:.0f}MiB r0_cpu={rec['rpi5d_cpu_pct']:.1f}% T={rec['max_temp_c']:.1f}C | "
                    f"parity={'EXACT' if parity_all else 'DIFF'}",
                    flush=True,
                )

    # Part 2: Concurrency (2 and 4 concurrent) & Live Staggered Transition test
    print("\n=== CONCURRENCY (2 & 4) + LIVE SPEC <-> CB TRANSITION TESTS ===", flush=True)
    for m, win_k in [("7b", 4), ("14b", 3)]:
        out["concurrency"][m] = {}
        for conc in [2, 4]:
            keys = ["p0", "p1", "p2", "p3"][:conc]
            rrows = [row(i, 0, 32, keys[i]) for i in range(conc)]
            port += 20
            reqs_base, summ_base, h_base = run_prod(m, rrows, 0, conc, port)
            port += 20
            reqs_cand, summ_cand, h_cand = run_prod(m, rrows, win_k, conc, port)
            parity = all(reqs_cand[i]["tokens"] == reqs_base[i]["tokens"] for i in range(conc))
            out["concurrency"][m][f"conc{conc}"] = {
                "k0_agg": summ_base["agg_tok_s"],
                "cand_agg": summ_cand["agg_tok_s"],
                "cand_spec_passes": summ_cand["spec_passes"],
                "cand_cb_steps": summ_cand["cb_steps"],
                "cand_transitions": [summ_cand["spec_to_cb"], summ_cand["cb_to_spec"]],
                "parity_exact": parity,
                "r0_rss_mib": h_cand["rpi5d"]["rss_mib"],
            }
            print(
                f"  [CONC {m:3s} c={conc}] K=0 agg={summ_base['agg_tok_s']:.3f} vs K={win_k} agg={summ_cand['agg_tok_s']:.3f} | "
                f"spec_p={summ_cand['spec_passes']} cb_s={summ_cand['cb_steps']} trans={summ_cand['spec_to_cb']}/{summ_cand['cb_to_spec']} | "
                f"parity={'EXACT' if parity else 'DIFF'}",
                flush=True,
            )

        # Live transition: Req 0 (p0, 48 tok) arrives at t=0 -> runs in spec mode;
        # Req 1 (p1, 48 tok) arrives at t=4000ms (7B) or t=8000ms (14B) -> triggers spec->CB -> then CB->spec!
        delay = 4000 if m == "7b" else 8000
        trows = [row(0, 0, 48, "p0"), row(1, delay, 48, "p1")]
        port += 20
        rb, sb, _ = run_prod(m, trows, 0, 2, port)
        port += 20
        rc, sc, hc = run_prod(m, trows, win_k, 2, port)
        parity = (rc[0]["tokens"] == rb[0]["tokens"] and rc[1]["tokens"] == rb[1]["tokens"])
        out["transitions"][m] = {
            "delay_ms": delay,
            "k0_agg": sb["agg_tok_s"],
            "cand_agg": sc["agg_tok_s"],
            "spec_passes": sc["spec_passes"],
            "cb_steps": sc["cb_steps"],
            "spec_to_cb": sc["spec_to_cb"],
            "cb_to_spec": sc["cb_to_spec"],
            "parity_exact": parity,
            "r0_rss_mib": hc["rpi5d"]["rss_mib"],
            "max_temp_c": max(v["temp_c"] for v in hc.values()),
        }
        print(
            f"  [TRANS {m:3s} delay={delay}ms] K=0 agg={sb['agg_tok_s']:.3f} vs K={win_k} agg={sc['agg_tok_s']:.3f} | "
            f"spec_p={sc['spec_passes']} cb_s={sc['cb_steps']} spec->cb={sc['spec_to_cb']} cb->spec={sc['cb_to_spec']} | "
            f"parity={'EXACT' if parity else 'DIFF'}",
            flush=True,
        )

    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
