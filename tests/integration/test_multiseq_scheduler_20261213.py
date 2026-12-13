#!/usr/bin/env python3
"""Loopback integration & token-ID parity test for Milestone 3:
Spawns two multiseq-worker processes (12/12 split of cpu_draft_05b_int4) over
local TCP, runs multiseq-scheduler in:
  1) serial mode (max_active_slots=1)
  2) continuous batching + chunked prefill (max_active_slots=2, chunk=4)
  3) continuous batching + SJF (max_active_slots=4, chunk=4, max_batch_tokens=8)
and asserts exact token-ID equality across all requests and clean process exit.
"""

import argparse
import os
import socket
import subprocess
import sys
import tempfile
import time


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def parse_req_tokens(stdout: str):
    tokens = {}
    summary = None
    for line in stdout.splitlines():
        if line.startswith("REQ "):
            fields = dict(tok.split("=", 1) for tok in line.split()[1:])
            rid = int(fields["id"])
            toks = [int(x) for x in fields["tokens"].split(",") if x]
            tokens[rid] = toks
        elif line.startswith("SUMMARY "):
            summary = line
    return tokens, summary


def run_mode(worker_bin, sched_bin, model_dir, req_file, max_slots,
             prefill_chunk, max_batch_tokens, policy):
    p0_ctrl = free_port()
    p1_ctrl = free_port()
    p1_data = free_port()

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"

    w1 = subprocess.Popen(
        [
            worker_bin,
            "--model-dir", model_dir,
            "--model-config", "qwen2_5_coder_0_5b",
            "--layers", "12:24",
            "--head",
            "--listen", f"127.0.0.1:{p1_ctrl}",
            "--data-listen", f"127.0.0.1:{p1_data}",
            "--max-pos", "128",
            "--max-slots", str(max(4, max_slots)),
            "--threads", "2",
            "--name", "stage1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    w0 = subprocess.Popen(
        [
            worker_bin,
            "--model-dir", model_dir,
            "--model-config", "qwen2_5_coder_0_5b",
            "--layers", "0:12",
            "--embed",
            "--listen", f"127.0.0.1:{p0_ctrl}",
            "--next", f"127.0.0.1:{p1_data}",
            "--max-pos", "128",
            "--max-slots", str(max(4, max_slots)),
            "--threads", "2",
            "--name", "stage0",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )

    try:
        time.sleep(0.3)
        res = subprocess.run(
            [
                sched_bin,
                "--replica", f"127.0.0.1:{p0_ctrl},127.0.0.1:{p1_ctrl}",
                "--requests", req_file,
                "--max-active-slots", str(max_slots),
                "--prefill-chunk", str(prefill_chunk),
                "--max-batch-tokens", str(max_batch_tokens),
                "--policy", policy,
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
    finally:
        w0_out, w0_err = w0.communicate(timeout=15)
        w1_out, w1_err = w1.communicate(timeout=15)

    if w0.returncode != 0 or w1.returncode != 0:
        raise RuntimeError(
            f"Worker exit non-zero: w0={w0.returncode} w1={w1.returncode}\n"
            f"w0_err:\n{w0_err}\nw1_err:\n{w1_err}"
        )

    tokens, summary = parse_req_tokens(res.stdout)
    return tokens, summary, res.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-bin", required=True)
    ap.add_argument("--scheduler-bin", required=True)
    ap.add_argument("--model-dir", required=True)
    args = ap.parse_args()

    # Mix of long and short prompts with staggered arrivals.
    workload = "\n".join([
        "# req_id arrive_ms max_tokens eos_token prompt_tokens...",
        "0 0 8 151645 9707 1879 374 264 10950 17847 13 9707 1879 374 264 10950 17847 13 198",
        "1 5 6 151645 9707 1879 374",
        "2 10 8 151645 1 2 3 4 5 6 7 8 9 10",
        "3 15 5 151645 755 374 279 4226 30",
        "4 20 6 151645 10 11 12 13 14 15 16 17 18 19 20 21",
    ]) + "\n"

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(workload)
        req_file = f.name

    try:
        modes = [
            ("serial_slots1", 1, 16, 16, "fifo"),
            ("cb_slots2_chunk4", 2, 4, 8, "fifo"),
            ("cb_slots4_chunk4_sjf", 4, 4, 8, "sjf"),
        ]
        ref_tokens = None
        for name, slots, chunk, max_bt, policy in modes:
            tokens, summary, full_out = run_mode(
                args.worker_bin, args.scheduler_bin, args.model_dir,
                req_file, slots, chunk, max_bt, policy,
            )
            print(f"[{name}] {summary}", flush=True)
            if len(tokens) != 5:
                raise AssertionError(f"{name}: expected 5 requests, got {len(tokens)}")
            if ref_tokens is None:
                ref_tokens = tokens
            else:
                for rid, expected in ref_tokens.items():
                    if tokens[rid] != expected:
                        raise AssertionError(
                            f"{name} req {rid} mismatch:\n"
                            f"  expected={expected}\n  actual={tokens[rid]}"
                        )
            print(f"PASS {name}: exact token-ID match across all 5 requests", flush=True)
    finally:
        if os.path.exists(req_file):
            os.remove(req_file)

    print("ALL MILESTONE 3 LOOPBACK INTEGRATION TESTS PASSED")


if __name__ == "__main__":
    main()
