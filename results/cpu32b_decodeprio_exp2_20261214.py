#!/usr/bin/env python3
"""Phase 2 / Experiment 2: Bounded decode-priority scheduling with ageing at
prefill_chunk=8, max_batch_tokens=8 on 32B TP-4 HTTP.
Compares ratio=0 (existing chunk=8 SRPF) vs ratio=2 (2:1 decode:prefill),
with optional --ratios flag so 3:1 is only run if 2:1 justifies it."""

import argparse
import json
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tokenizers import Tokenizer

from cpu7b_multiseq_bench_20261213 import HOSTS, PROMPTS, SSH, TOKENIZER_PATH, read_cpu_and_health
from cpu_tp4_humaneval_20261213 import SERVER_PY
from cpu32b_tp4_longprompt_conc4_20261213 import build_long_coding_prompts
from cpu32b_prefill_chunk_sweep_20261213 import (
    ALL_HOSTS,
    REF_JSON,
    http_json,
    http_stream_timed,
    snapshot_health,
    summarize_workload,
)

SHARDS_32B = [
    ("stevef@192.168.10.6", "192.168.10.6", "/home/stevef/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon-decodeprio", "/home/stevef/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r0_20261213"),
    ("pi@192.168.10.3",     "192.168.10.3", "/home/pi/dev/littlebit.axcl/multiseq-build-20261213/tp-daemon-decodeprio", "/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r1_20261213"),
    ("pi@192.168.10.4",     "192.168.10.4", "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon-decodeprio", "/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r2_20261213"),
    ("pi@192.168.10.2",     "192.168.10.2", "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon-decodeprio", "/home/pi/dev/littlebit.axcl/models/cpu_qwen32b_tp4_r3_20261213"),
]


def run_ratio(ratio: int, port: int, base_port: int, long_prompts: list[tuple[str, str]]):
    tag = "SRPF_c8" if ratio == 0 else f"DECODE_PRIO_{ratio}to1_c8"
    print(f"\n==================== 32B EXP2: {tag} (ratio={ratio}, chunk=8, max_batch_tokens=8) ====================", flush=True)
    pre = {h: read_cpu_and_health(h) for h in ALL_HOSTS}

    cmd = [
        sys.executable, "-u", SERVER_PY,
        "--tokenizer", TOKENIZER_PATH,
        "--model-config", "qwen2_5_coder_32b",
        "--model-id", "qwen2.5-coder-32b-int4-tp4",
        "--host", "127.0.0.1", "--port", str(port),
        "--base-port", str(base_port),
        "--max-pos", "1024",
        "--max-slots", "4",
        "--prefill-chunk", "8",
        "--max-batch-tokens", "8",
        "--max-queue", "8",
        "--threads", "4",
    ]
    for r, (ssh_t, ip, bpath, sdir) in enumerate(SHARDS_32B):
        bin_spec = f"LITTLEBIT_DECODE_PREFILL_RATIO={ratio} {bpath}" if r == 0 else bpath
        cmd.extend(["--rank-spec", f"{ssh_t}|{ip}|{bin_spec}|{sdir}"])

    srv = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    rec = {"ratio": ratio, "tag": tag, "workloads": {}, "health": {}, "shutdown_clean": False}
    try:
        deadline = time.monotonic() + 120.0
        while time.monotonic() < deadline:
            if srv.poll() is not None:
                _, err = srv.communicate(timeout=5)
                raise RuntimeError(f"server exited early ({srv.returncode}): {err}")
            try:
                code, body = http_json(port, "GET", "/health", timeout=5)
                if code == 200 and body and body.get("status") == "ok":
                    print(f"SERVER_READY {tag} config={body['config']}", flush=True)
                    break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("server did not become healthy")

        # Workload 1: 4 simultaneous long coding prompts (522-559 tok), max_tokens=128
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(http_stream_timed, port, name, text, 128, t0, 0.0, 1800) for name, text in long_prompts]
            res1 = [f.result(timeout=1800) for f in futs]
        w1 = time.monotonic() - t0
        rec["workloads"]["W1_4long"] = summarize_workload(8, f"r{ratio}_W1", res1, w1)
        rec["health"]["W1_4long"] = snapshot_health(f"r{ratio}_W1", pre)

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
        rec["workloads"]["W2_mixed"] = summarize_workload(8, f"r{ratio}_W2", res2, w2)
        rec["health"]["W2_mixed"] = snapshot_health(f"r{ratio}_W2", pre)
    finally:
        srv.send_signal(signal.SIGTERM)
        _, serr = srv.communicate(timeout=40)
        if srv.returncode != 0:
            print(f"SERVER_STDERR({tag}):\n{serr}", file=sys.stderr, flush=True)
        all_clean = True
        for h in ALL_HOSTS:
            out = subprocess.run(
                SSH + [HOSTS[h]["ssh"], "pgrep -af '[t]p-daemon' || echo CLEAN"],
                text=True, capture_output=True, check=True,
            ).stdout.strip()
            print(f"SHUTDOWN[{tag}] {h} procs={out}", flush=True)
            if out != "CLEAN":
                all_clean = False
        rec["shutdown_clean"] = all_clean
        assert all_clean, f"Leftover tp-daemon after {tag}"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratios", default="0,2", help="Comma-separated decode:prefill ratios (e.g. 0,2)")
    ap.add_argument("--out-jsonl", default="/home/stevef/dev/littlebit.axcl/results/cpu32b_decodeprio_exp2_20261214.jsonl")
    args = ap.parse_args()

    tok = Tokenizer.from_file(TOKENIZER_PATH)
    long_prompts = build_long_coding_prompts(tok)
    with open(REF_JSON) as f:
        omen_p0_32 = json.load(f)["prompts"]["p0"]["token_ids"]

    ratios = [int(x) for x in args.ratios.split(",") if x.strip()]
    all_recs = []
    out_p = Path(args.out_jsonl)
    with out_p.open("w") as jf:
        for idx, ratio in enumerate(ratios):
            rec = run_ratio(ratio, 18920 + idx, 21500 + idx * 40, long_prompts)
            all_recs.append(rec)
            jf.write(json.dumps(rec) + "\n")
            jf.flush()

    print("\n==================== PARITY CHECK (DECODE-PRIO vs SRPF_c8) ====================", flush=True)
    base_rec = all_recs[0]
    for rec in all_recs:
        tag = rec["tag"]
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
                print(f"PARITY {tag:22s} {wname} {lbl:13s} vs_base={st}{extra}", flush=True)

    print("\nALL 32B EXP2 DECODE-PRIORITY TESTS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
