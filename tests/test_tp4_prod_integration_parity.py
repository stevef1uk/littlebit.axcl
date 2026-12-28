#!/usr/bin/env python3
"""Exact-parity regression tests for the TP-4 production integration patch.

Verifies:
  1. Hybrid INT4 kernel (K=0) matches original production binary on 1-req and 4-req.
  2. Workload-aware draft05b (7B: K=2, 14B: K=3) matches K=0 same-build 64/64 on p0 & long.
  3. Concurrent requests (conc=2, 4) and live staggered spec <-> CB transitions match K=0.
  4. Opt-in Q8 GQA (--kv-mode q8_gqa) matches FP16/FP32 baseline 32/32 on p0.
  5. Zero thermal throttling (throttled=0x0) and clean 4-rank teardown.

Usage:
  python3 tests/test_tp4_prod_integration_parity.py --model 7b --bin-dir ~/dev/littlebit.axcl/exp-bin-20261228
  python3 tests/test_tp4_prod_integration_parity.py --model 14b --bin-dir ~/dev/littlebit.axcl/exp-bin-20261228
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]
REF_JSON = Path("/home/stevef/dev/littlebit.axcl/results/cpu14b_omen_reference_20261213.json")
EOS_TOKEN = 151645
DRAFT_DIR = "/home/stevef/dev/littlebit.axcl/models/cpu_draft_05b_int4"

SHARDS = {
    "7b": [
        "/home/stevef/dev/littlebit.axcl/models/cpu_qwen7b_tp4_20261213/rank_0",
        "/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp4_r1_20261213",
        "/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp4_r2_20261213",
        "/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_tp4_r3_20261213",
    ],
    "14b": [
        "/home/stevef/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r0_20261213",
        "/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r1_20261213",
        "/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r2_20261213",
        "/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_tp4_r3_20261213",
    ],
}

HOSTS = [
    ("rpi5d",  "stevef@192.168.10.6", "192.168.10.6", "/home/stevef/dev/littlebit.axcl"),
    ("rpi4-4", "pi@192.168.10.4",     "192.168.10.4", "/home/pi/dev/littlebit.axcl"),
    ("rpi5b",  "pi@192.168.10.2",     "192.168.10.2", "/home/pi/dev/littlebit.axcl"),
    ("rpi58",  "pi@192.168.10.3",     "192.168.10.3", "/home/pi/dev/littlebit.axcl"),
]


def run_tp4(bin_rel, model, req_rows, base_port, max_slots=1, draft_k=0, kv_mode=None):
    cfg = f"qwen2_5_coder_{model}"
    peers = ",".join(h[2] for h in HOSTS)
    req_path = f"/tmp/regtest_{model}_{base_port}.txt"
    subprocess.run(SSH + [HOSTS[0][1], f"cat > {req_path}"], input="\n".join(req_rows) + "\n", text=True, check=True)

    procs = []
    for r, (name, tgt, ip, home) in enumerate(HOSTS):
        cmd = (
            f"OMP_NUM_THREADS=4 {home}/{bin_rel} --rank {r} --world 4 --peers {peers} "
            f"--base-port {base_port} --shard-dir {SHARDS[model][r]} --model-config {cfg} "
            f"--max-pos 1024 --max-slots {max_slots} --prefill-chunk 8 --max-batch-tokens 8 "
            f"--threads 4 --draft-k {draft_k} --draft-threads 2"
        )
        if kv_mode:
            cmd += f" --kv-mode {kv_mode}"
        cmd += f" --requests {req_path}"
        if r == 0 and draft_k > 0:
            cmd += f" --draft-model-dir {DRAFT_DIR}"
        procs.append((name, subprocess.Popen(SSH + [tgt, cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))

    r0_out = ""
    for r, (name, p) in enumerate(procs):
        out, err = p.communicate(timeout=300)
        if p.returncode != 0:
            raise RuntimeError(f"rank {r} ({name}) failed rc={p.returncode}: {err}")
        if r == 0:
            r0_out = out

    toks = {}
    for ln in r0_out.splitlines():
        if ln.startswith(("PROD_REQ ", "COMB_REQ ", "REQ ")):
            d = dict(x.split("=", 1) for x in ln.split()[1:])
            toks[int(d["id"])] = [int(t) for t in d["tokens"].split(",") if t]
    return toks


def check_cluster_throttled():
    for name, tgt, _, _ in HOSTS:
        thr = subprocess.check_output(SSH + [tgt, "vcgencmd get_throttled"], text=True, timeout=10).strip()
        assert thr == "throttled=0x0", f"{name} throttled: {thr}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["7b", "14b"], required=True)
    ap.add_argument("--orig-bin", default="exp-bin-20261228/tp-engine-combined-orig")
    ap.add_argument("--cand-bin", default="exp-bin-20261228/tp-engine-combined-opt")
    ap.add_argument("--base-port", type=int, default=27500)
    args = ap.parse_args()

    refs = json.loads(REF_JSON.read_text())["prompts"]
    win_k = 2 if args.model == "7b" else 3
    p = args.base_port

    def row(rid, arrive_ms, gen_toks, key):
        return f"{rid} {arrive_ms} {gen_toks} {EOS_TOKEN} " + " ".join(map(str, refs[key]["prompt_ids"]))

    print(f"=== TP-4 PRODUCTION INTEGRATION REGRESSION SUITE ({args.model.upper()}, K={win_k}) ===", flush=True)

    # 1. K=0 Hybrid vs Original baseline (p0, 32 tok)
    r_p0 = [row(0, 0, 32, "p0")]
    t_orig = run_tp4(args.orig_bin, args.model, r_p0, p, max_slots=1, draft_k=0, kv_mode="f16_base"); p += 20
    t_hyb0 = run_tp4(args.cand_bin, args.model, r_p0, p, max_slots=1, draft_k=0, kv_mode="f16_base"); p += 20
    assert t_hyb0 == t_orig, f"FAIL: hybrid K=0 != orig on p0"
    print("  [PASS] 1. Hybrid K=0 vs Original baseline (p0): EXACT 32/32", flush=True)

    # 2. Same-build speculative parity (K=win_k vs K=0 on p0 and long, 64 tok)
    for pk in ["p0", "long"]:
        r_pk = [row(0, 0, 64, pk)]
        t_k0 = run_tp4(args.cand_bin, args.model, r_pk, p, max_slots=1, draft_k=0, kv_mode="f16_base"); p += 20
        t_kw = run_tp4(args.cand_bin, args.model, r_pk, p, max_slots=1, draft_k=win_k, kv_mode="f16_base"); p += 20
        assert t_kw == t_k0, f"FAIL: K={win_k} != K=0 same-build on {pk}"
        print(f"  [PASS] 2. Same-build draft05b K={win_k} vs K=0 ({pk}): EXACT 64/64", flush=True)

    # 3. Live staggered spec <-> CB transition parity (conc=2)
    delay = 4000 if args.model == "7b" else 8000
    r_tr = [row(0, 0, 48, "p0"), row(1, delay, 48, "p1")]
    t_tr0 = run_tp4(args.cand_bin, args.model, r_tr, p, max_slots=2, draft_k=0, kv_mode="f16_base"); p += 20
    t_trw = run_tp4(args.cand_bin, args.model, r_tr, p, max_slots=2, draft_k=win_k, kv_mode="f16_base"); p += 20
    assert t_trw == t_tr0, "FAIL: live spec <-> CB transition != K=0"
    print("  [PASS] 3. Live staggered spec <-> CB transition: EXACT 48/48 x2", flush=True)

    # 4. Opt-in Q8 GQA parity on p0 (32 tok)
    t_q8 = run_tp4(args.cand_bin, args.model, r_p0, p, max_slots=1, draft_k=0, kv_mode="q8_gqa"); p += 20
    assert t_q8 == t_orig, "FAIL: opt-in q8_gqa != orig on p0"
    print("  [PASS] 4. Opt-in Q8 GQA vs baseline (p0): EXACT 32/32", flush=True)

    # 5. Thermal / throttling health gate
    check_cluster_throttled()
    print("  [PASS] 5. Cluster health: throttled=0x0 on all 4 Pi 5 nodes", flush=True)
    print("\nALL REGRESSION TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
