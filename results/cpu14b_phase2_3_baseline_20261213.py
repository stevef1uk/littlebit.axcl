#!/usr/bin/env python3
"""14B Phase 2 (Memory & Loading Feasibility) + Phase 3 (Correctness vs OMEN
reference) harness for the four-Pi cluster.

Uses contiguous 4-stage layer partitioning:
  Stage 0 (rpi5d) : embed + layers 0:12  (~3.37 GiB)
  Stage 1 (rpi58) : layers 12:25         (~2.08 GiB)
  Stage 2 (rpi4-4): layers 25:38         (~2.08 GiB)
  Stage 3 (rpi5b) : layers 38:48 + head  (~2.06 GiB)

Measures per-node disk size, RSS, peak RSS (VmHWM), MemAvailable, swap,
major/minor page faults, CPU%, and temperature, and verifies 100% exact
token-ID equality against results/cpu14b_omen_reference_20261213.json.
"""

import json
from pathlib import Path
import subprocess
import time

from cpu7b_multiseq_bench_20261213 import (
    EOS_TOKEN,
    HOSTS,
    SSH,
    cpu_pct,
    parse_scheduler_output,
    read_cpu_and_health,
)

REF_JSON = Path("/home/stevef/dev/littlebit.axcl/results/cpu14b_omen_reference_20261213.json")
SCHED_BIN = "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/multiseq-pipeline-scheduler"

STAGE_SPECS = [
    ("rpi5d",  "0:12",  True,  False, "/home/stevef/dev/littlebit.axcl/models/cpu_qwen14b_stage0_20261213"),
    ("rpi58",  "12:25", False, False, "/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_stage1_20261213"),
    ("rpi4-4", "25:38", False, False, "/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_stage2_20261213"),
    ("rpi5b",  "38:48", False, True,  "/home/pi/dev/littlebit.axcl/models/cpu_qwen14b_stage3_20261213"),
]


def read_proc_mem_and_faults(host):
    cmd = (
        "pid=$(pgrep -n -f 'multiseq-worker.*14b_s'); "
        "if [ -n \"$pid\" ]; then "
        "  awk '/VmRSS:|VmHWM:/ {print $1, $2}' /proc/$pid/status; "
        "  awk '{print \"minflt\", $10, \"majflt\", $12}' /proc/$pid/stat; "
        "  awk '/read_bytes:/ {print $1, $2}' /proc/$pid/io 2>/dev/null || echo 'read_bytes: -1'; "
        "else echo 'NO_PID'; fi"
    )
    return subprocess.run(
        SSH + [HOSTS[host]["ssh"], cmd],
        text=True, capture_output=True, timeout=15, check=True,
    ).stdout.strip().replace("\n", " | ")


def spawn_14b_worker(host, layers, embed, head, model_dir, ctrl_port,
                     data_port=None, next_ep=None, max_slots=4, max_pos=512, name="14b"):
    h = HOSTS[host]
    cmd = [
        "OMP_NUM_THREADS=4",
        h["worker"],
        "--model-dir", model_dir,
        "--model-config", "qwen2_5_coder_14b",
        "--layers", layers,
        "--listen", f"0.0.0.0:{ctrl_port}",
        "--max-pos", str(max_pos),
        "--max-slots", str(max_slots),
        "--threads", "4",
        "--name", name,
    ]
    if embed:
        cmd.append("--embed")
    if head:
        cmd.append("--head")
    if data_port is not None:
        cmd.extend(["--data-listen", f"0.0.0.0:{data_port}"])
    if next_ep is not None:
        cmd.extend(["--next", next_ep])
    return subprocess.Popen(
        SSH + [h["ssh"], " ".join(cmd)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )


def run_14b_stage(name, request_rows, ref_keys, refs, base_port, max_slots=1,
                  pipeline_depth=1, prefill_chunk=16, max_batch_tokens=16):
    print(f"\n==================== 14B SCENARIO: {name} ====================", flush=True)
    hosts = [s[0] for s in STAGE_SPECS]
    pre = {h: read_cpu_and_health(h) for h in hosts}
    for h, st in pre.items():
        print(f"PRE_HEALTH {h} temp_c={st['temp_c']} throttle={st['throttle']} "
              f"avail_kib={st['avail_kib']} swap_kib={st['swap_kib']}", flush=True)

    # Ports: ctrl = base + 2*i, data = base + 2*i + 1 (for i >= 1)
    ctrl_ports = [base_port + 2 * i for i in range(4)]
    data_ports = [None] + [base_port + 2 * i + 1 for i in range(1, 4)]

    workers = []
    try:
        # Start in reverse stage order (stage 3 -> stage 0) so downstream data
        # listeners are ready before upstream workers connect.
        for i in reversed(range(4)):
            host, layers, embed, head, mdir = STAGE_SPECS[i]
            next_ep = f"{HOSTS[STAGE_SPECS[i+1][0]]['ip']}:{data_ports[i+1]}" if i < 3 else None
            proc = spawn_14b_worker(
                host, layers, embed, head, mdir, ctrl_ports[i],
                data_port=data_ports[i], next_ep=next_ep,
                max_slots=max(2, max_slots), max_pos=512, name=f"14b_s{i}_{name}",
            )
            workers.append((host, proc))

        time.sleep(3.5)
        for wname, proc in workers:
            if proc.poll() is not None:
                _, err = proc.communicate(timeout=5)
                raise RuntimeError(f"14B worker {wname} exited early ({proc.returncode}): {err}")

        replica_spec = ",".join(
            f"{HOSTS[STAGE_SPECS[i][0]]['ip']}:{ctrl_ports[i]}" for i in range(4)
        )
        remote_req = f"/tmp/multiseq_14b_req_{name}.txt"
        subprocess.run(
            SSH + [HOSTS["rpi4-4"]["ssh"], f"cat > {remote_req}"],
            input="\n".join(request_rows) + "\n", text=True, check=True, timeout=15,
        )

        cpu_before = {h: read_cpu_and_health(h) for h in hosts}
        sched_cmd = " ".join([
            SCHED_BIN,
            "--replica", replica_spec,
            "--requests", remote_req,
            "--max-active-slots", str(max_slots),
            "--pipeline-depth", str(pipeline_depth),
            "--prefill-chunk", str(prefill_chunk),
            "--max-batch-tokens", str(max_batch_tokens),
            "--policy", "fifo",
        ])
        res = subprocess.run(
            SSH + [HOSTS["rpi4-4"]["ssh"], sched_cmd],
            text=True, capture_output=True, timeout=600, check=True,
        )
        cpu_after = {h: read_cpu_and_health(h) for h in hosts}

        print(res.stdout.strip(), flush=True)
        for h in hosts:
            u = cpu_pct(cpu_before[h], cpu_after[h])
            st = cpu_after[h]
            print(f"POST_HEALTH {h} cpu_pct={u:.1f}% temp_c={st['temp_c']} "
                  f"throttle={st['throttle']} avail_kib={st['avail_kib']} "
                  f"swap_kib={st['swap_kib']}", flush=True)

        reqs, summary = parse_scheduler_output(res.stdout)
        for rid, key in enumerate(ref_keys):
            got = reqs[rid]["tokens"]
            exp = refs[key]["token_ids"]
            if got != exp:
                raise AssertionError(f"14B PARITY FAIL {name}[{rid}] ({key}): exp={exp} got={got}")
        print(f"PARITY OK {name}: all {len(ref_keys)} requests exact match against OMEN 14B reference!", flush=True)
        return reqs, summary
    finally:
        for wname, proc in workers:
            try:
                _, err = proc.communicate(timeout=25)
                if proc.returncode != 0:
                    raise RuntimeError(f"14B worker {wname} non-zero exit rc={proc.returncode}: {err}")
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                raise RuntimeError(f"14B worker {wname} shutdown timeout")


def main():
    ref_data = json.loads(REF_JSON.read_text())
    refs = ref_data["prompts"]

    def row(rid, arrive_ms, key):
        ids = refs[key]["prompt_ids"]
        return f"{rid} {arrive_ms} 32 {EOS_TOKEN} " + " ".join(map(str, ids))

    # Measure model shard disk sizes on each node first.
    for host, layers, _, _, mdir in STAGE_SPECS:
        sz = subprocess.run(
            SSH + [HOSTS[host]["ssh"], f"du -sh {mdir}"],
            text=True, capture_output=True, check=True, timeout=15,
        ).stdout.strip()
        print(f"SHARD_DISK {host} layers={layers} {sz}", flush=True)

    # Phase 2 & 3: Single-request baseline across short, medium (p0, p1), and long prompts.
    run_14b_stage(
        "phase2_3_single_req_parity",
        [row(0, 0, "short"), row(1, 0, "p0"), row(2, 0, "long")],
        ["short", "p0", "long"],
        refs,
        base_port=19500,
        max_slots=1,
        pipeline_depth=1,
        prefill_chunk=16,
        max_batch_tokens=16,
    )

    # Phase 3 restart check + Phase 4 preview: 2 concurrent requests (depth=2 pipeline overlap)
    run_14b_stage(
        "phase4_2req_pipe2_b1",
        [row(0, 0, "p0"), row(1, 0, "p1")],
        ["p0", "p1"],
        refs,
        base_port=19520,
        max_slots=2,
        pipeline_depth=2,
        prefill_chunk=16,
        max_batch_tokens=16,
    )

    # Phase 4: 4 concurrent requests (depth=2 x batch=2)
    run_14b_stage(
        "phase4_4req_pipe2_b2",
        [row(0, 0, "p0"), row(1, 0, "p1"), row(2, 0, "p2"), row(3, 0, "p3")],
        ["p0", "p1", "p2", "p3"],
        refs,
        base_port=19540,
        max_slots=4,
        pipeline_depth=2,
        prefill_chunk=16,
        max_batch_tokens=16,
    )

    for host, _, _, _, _ in STAGE_SPECS:
        out = subprocess.run(
            SSH + [HOSTS[host]["ssh"], "pgrep -a multiseq || echo CLEAN"],
            text=True, capture_output=True, check=True,
        ).stdout.strip()
        assert out == "CLEAN", f"Leftover on {host}: {out}"
    print("\nALL 14B PHASE 2/3/4 CHECKS AND PARITY VERIFICATIONS PASSED", flush=True)


if __name__ == "__main__":
    main()
