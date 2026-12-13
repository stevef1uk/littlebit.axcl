#!/usr/bin/env python3
"""Milestone 4B: Isolated two-microbatch pipeline overlap benchmark on 4 Pis.

Uses the exact same prompts, max_tokens=32, chunk=16, max_pos=512, and
OMP_NUM_THREADS=4 as cpu7b_multiseq_bench_20261213.py, comparing:
  1) 2req_pipe2_1rep_b1     (1 rep, slots=2, depth=2: 2 lanes x batch=1)
  2) 4req_pipe2_2rep_b1     (2 reps, slots=2, depth=2: 2 lanes x batch=1 each)
  3) 8req_cb_2rep_b4_d1     (2 reps, slots=4, depth=1: 1 lane  x batch=4 each)
  4) 8req_pipe2_2rep_b2_d2  (2 reps, slots=4, depth=2: 2 lanes x batch=2 each)
  5) mixed_pipe2_chunk16    (1 rep, slots=2, depth=2: long 177 + short 21)

Checks exact token-ID equality against the saved slots=1 references in
results/cpu7b_multiseq_bench_srpf_20261213.txt.
"""

import subprocess
import time
from pathlib import Path
from tokenizers import Tokenizer

from cpu7b_multiseq_bench_20261213 import (
    EOS_TOKEN,
    HOSTS,
    PROMPTS,
    SSH,
    TOKENIZER_PATH,
    cpu_pct,
    parse_scheduler_output,
    read_cpu_and_health,
    spawn_worker,
)

PIPE_SCHED = "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/multiseq-pipeline-scheduler"
REF_LOG = Path("/home/stevef/dev/littlebit.axcl/results/cpu7b_multiseq_bench_srpf_20261213.txt")


def load_saved_references():
    """Extract reference token IDs for p0, p1, p2, p3, long, short from the
    slots=1 scenarios in REF_LOG."""
    refs = {}
    scenario = None
    for line in REF_LOG.read_text().splitlines():
        if line.startswith("==================== SCENARIO: "):
            scenario = line.split("SCENARIO: ")[1].split(" ")[0]
        elif line.startswith("REQ "):
            fields = dict(tok.split("=", 1) for tok in line.split()[1:])
            rid = int(fields["id"])
            toks = [int(x) for x in fields["tokens"].split(",") if x]
            if scenario == "4req_replicas_b1":
                refs[f"p{rid}"] = toks
            elif scenario == "mixed_serial_b1":
                refs["long" if rid == 0 else "short"] = toks
    assert len(refs) == 6, f"Expected 6 saved refs, got {list(refs.keys())}"
    return refs


def run_scenario(name, use_two_replicas, max_active_slots, pipeline_depth,
                 prefill_chunk, max_batch_tokens, request_rows, base_port):
    print(f"\n==================== SCENARIO: {name} ====================", flush=True)
    active_hosts = ["rpi5d", "rpi58"] + (["rpi4-4", "rpi5b"] if use_two_replicas else [])
    pre = {h: read_cpu_and_health(h) for h in active_hosts}
    for h, st in pre.items():
        print(f"PRE_HEALTH {h} temp_c={st['temp_c']} throttle={st['throttle']} "
              f"avail_kib={st['avail_kib']} swap_kib={st['swap_kib']}", flush=True)

    workers = []
    replica_args = []
    worker_slots = max(4, max_active_slots)
    try:
        r0_c0, r0_c1, r0_d1 = base_port, base_port + 1, base_port + 2
        workers.append((
            "rpi58",
            spawn_worker("rpi58", "14:28", False, True, r0_c1, data_port=r0_d1,
                         max_slots=worker_slots, name=f"{name}_r0s1"),
        ))
        workers.append((
            "rpi5d",
            spawn_worker("rpi5d", "0:14", True, False, r0_c0,
                         next_ep=f"{HOSTS['rpi58']['ip']}:{r0_d1}",
                         max_slots=worker_slots, name=f"{name}_r0s0"),
        ))
        replica_args.extend([
            "--replica",
            f"{HOSTS['rpi5d']['ip']}:{r0_c0},{HOSTS['rpi58']['ip']}:{r0_c1}",
        ])

        if use_two_replicas:
            r1_c0, r1_c1, r1_d1 = base_port + 10, base_port + 11, base_port + 12
            workers.append((
                "rpi5b",
                spawn_worker("rpi5b", "14:28", False, True, r1_c1, data_port=r1_d1,
                             max_slots=worker_slots, name=f"{name}_r1s1"),
            ))
            workers.append((
                "rpi4-4",
                spawn_worker("rpi4-4", "0:14", True, False, r1_c0,
                             next_ep=f"{HOSTS['rpi5b']['ip']}:{r1_d1}",
                             max_slots=worker_slots, name=f"{name}_r1s0"),
            ))
            replica_args.extend([
                "--replica",
                f"{HOSTS['rpi4-4']['ip']}:{r1_c0},{HOSTS['rpi5b']['ip']}:{r1_c1}",
            ])

        workload_text = "\n".join(request_rows) + "\n"
        remote_req = f"/tmp/multiseq_pipe_req_{name}.txt"
        subprocess.run(
            SSH + [HOSTS["rpi4-4"]["ssh"], f"cat > {remote_req}"],
            input=workload_text, text=True, check=True, timeout=15,
        )

        time.sleep(2.5)
        for wname, proc in workers:
            if proc.poll() is not None:
                _, err = proc.communicate(timeout=5)
                raise RuntimeError(f"Worker {wname} exited early ({proc.returncode}): {err}")

        cpu_before = {h: read_cpu_and_health(h) for h in active_hosts}

        sched_cmd = " ".join([
            PIPE_SCHED,
            *replica_args,
            "--requests", remote_req,
            "--max-active-slots", str(max_active_slots),
            "--pipeline-depth", str(pipeline_depth),
            "--prefill-chunk", str(prefill_chunk),
            "--max-batch-tokens", str(max_batch_tokens),
            "--policy", "fifo",
        ])
        res = subprocess.run(
            SSH + [HOSTS["rpi4-4"]["ssh"], sched_cmd],
            text=True, capture_output=True, timeout=360, check=True,
        )
        cpu_after = {h: read_cpu_and_health(h) for h in active_hosts}

        print(res.stdout.strip(), flush=True)
        for h in active_hosts:
            util = cpu_pct(cpu_before[h], cpu_after[h])
            st = cpu_after[h]
            print(f"POST_HEALTH {h} cpu_pct={util:.1f}% temp_c={st['temp_c']} "
                  f"throttle={st['throttle']} avail_kib={st['avail_kib']} "
                  f"swap_kib={st['swap_kib']}", flush=True)

        reqs, summary = parse_scheduler_output(res.stdout)
        return reqs, summary
    finally:
        for wname, proc in workers:
            try:
                _, err = proc.communicate(timeout=20)
                if proc.returncode != 0:
                    print(f"WARN worker {wname} rc={proc.returncode} err={err.strip()}", flush=True)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()


def main():
    refs = load_saved_references()
    tok = Tokenizer.from_file(TOKENIZER_PATH)
    encoded = {k: tok.encode(v).ids for k, v in PROMPTS.items()}
    max_tok = 32

    def row(rid, arrive_ms, key):
        return f"{rid} {arrive_ms} {max_tok} {EOS_TOKEN} " + " ".join(map(str, encoded[key]))

    req8 = [
        row(0, 0, "p0"), row(1, 0, "p1"), row(2, 0, "p2"), row(3, 0, "p3"),
        row(4, 0, "p0"), row(5, 0, "p1"), row(6, 0, "p2"), row(7, 0, "p3"),
    ]
    req8_keys = ["p0", "p1", "p2", "p3", "p0", "p1", "p2", "p3"]

    scenarios = [
        ("2req_pipe2_1rep_b1", False, 2, 2, 16, 16, [row(0, 0, "p0"), row(1, 0, "p1")], 19300, ["p0", "p1"]),
        ("4req_pipe2_2rep_b1", True, 2, 2, 16, 16, [row(0, 0, "p0"), row(1, 0, "p1"), row(2, 0, "p2"), row(3, 0, "p3")], 19320, ["p0", "p1", "p2", "p3"]),
        ("8req_cb_2rep_b4_d1", True, 4, 1, 16, 16, req8, 19340, req8_keys),
        ("8req_pipe2_2rep_b2_d2", True, 4, 2, 16, 16, req8, 19360, req8_keys),
        ("mixed_pipe2_chunk16", False, 2, 2, 16, 16, [row(0, 0, "long"), row(1, 500, "short")], 19380, ["long", "short"]),
    ]

    all_reqs = {}
    for name, two_rep, slots, depth, chunk, max_bt, rows, port, keys in scenarios:
        reqs, _ = run_scenario(name, two_rep, slots, depth, chunk, max_bt, rows, port)
        all_reqs[name] = (reqs, keys)

    print("\n==================== PARITY CHECKS ====================", flush=True)
    for name, (reqs, keys) in all_reqs.items():
        for rid, key in enumerate(keys):
            got = reqs[rid]["tokens"]
            exp = refs[key]
            if got != exp:
                raise AssertionError(
                    f"PARITY FAIL {name}[{rid}] ({key}):\n  exp={exp}\n  got={got}"
                )
        print(f"PARITY OK {name}: all {len(keys)} requests exact match (32 tokens each)", flush=True)

    print("\nALL 5 PIPELINE OVERLAP SCENARIOS AND PARITY CHECKS PASSED", flush=True)


if __name__ == "__main__":
    main()
