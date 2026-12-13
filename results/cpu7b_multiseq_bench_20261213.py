#!/usr/bin/env python3
"""Milestone 4: Four-Pi 7B continuous-batching & chunked-prefill benchmark.

Compares:
  1) 1req_baseline              (1 replica, slots=1, 1 prompt)
  2) 2req_replicas_b1           (2 replicas, slots=1 each, 2 simultaneous prompts)
  3) 2req_cb_1rep_b2            (1 replica, slots=2, same 2 simultaneous prompts)
  4) 4req_replicas_b1           (2 replicas, slots=1 each, 4 simultaneous prompts)
  5) 4req_cb_2rep_b2            (2 replicas, slots=2 each, same 4 simultaneous prompts)
  6) mixed_serial_b1            (1 replica, slots=1, long prompt + staggered short prompt)
  7) mixed_cb_chunk16           (1 replica, slots=2, chunk=16, same mixed workload)

Measures TTFT, TPOT, completion latency, queueing time, aggregate throughput,
per-node CPU utilisation, and host health (temp, throttle, RAM, swap), and
verifies 100% exact token-ID equality against the slots=1 reference.
"""

import json
import os
import subprocess
import sys
import tempfile
import time

from tokenizers import Tokenizer


SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]

HOSTS = {
    "rpi5d": {
        "ssh": "stevef@192.168.10.6",
        "ip": "192.168.10.6",
        "worker": "/home/stevef/dev/littlebit.axcl/multiseq-bin-20261213/multiseq-worker",
        "model": "/home/stevef/dev/littlebit.axcl/models/cpu_qwen7b_full_cpu_20261211_1422",
    },
    "rpi58": {
        "ssh": "pi@192.168.10.3",
        "ip": "192.168.10.3",
        "worker": "/home/pi/dev/littlebit.axcl/multiseq-build-20261213/multiseq-worker",
        "model": "/home/pi/dev/littlebit.axcl/cpu7b-stage1-20261211-1441",
    },
    "rpi4-4": {
        "ssh": "pi@192.168.10.4",
        "ip": "192.168.10.4",
        "worker": "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/multiseq-worker",
        "scheduler": "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/multiseq-scheduler",
        "model": "/home/pi/dev/littlebit.axcl/models/cpu_qwen7b_full_cpu_20261211_1422",
    },
    "rpi5b": {
        "ssh": "pi@192.168.10.2",
        "ip": "192.168.10.2",
        "worker": "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/multiseq-worker",
        "model": "/home/pi/dev/littlebit.axcl/cpu7b-replica-tail-20261211-2335",
    },
}

TOKENIZER_PATH = (
    "/home/stevef/dev/littlebit.axcl/models/"
    "qwen2.5-coder-14b-instruct-bf16-20261213/tokenizer.json"
)
EOS_TOKEN = 151645

PROMPTS = {
    "p0": (
        "Write a concise Python function merge_intervals(intervals) that merges "
        "overlapping [start, end] pairs without mutating the input list.\n"
        "```python\ndef merge_intervals(intervals):\n"
    ),
    "p1": (
        "Write a concise Python function lru_cache_get_put() implementing a "
        "fixed-capacity LRU cache using collections.OrderedDict.\n"
        "```python\nfrom collections import OrderedDict\nclass LRUCache:\n"
    ),
    "p2": (
        "Write a Python function binary_search_left(nums, target) that returns "
        "the leftmost index where target can be inserted in sorted nums.\n"
        "```python\ndef binary_search_left(nums, target):\n"
    ),
    "p3": (
        "Write a Python function flatten_json(obj, prefix='') that flattens "
        "nested dicts into dot-separated keys.\n"
        "```python\ndef flatten_json(obj, prefix=''):\n"
    ),
    "short": "Return the sum of squares of 1..n in Python:\n```python\ndef sum_sq(n):\n",
    "long": (
        "You are reviewing a Python data-pipeline module that processes sensor "
        "telemetry records from an embedded Raspberry Pi cluster. Each record "
        "has a timestamp in milliseconds, a host identifier, CPU temperature in "
        "Celsius, throttle bitmask, available memory in KiB, and token latency "
        "samples. Records may arrive out of order, contain duplicate timestamps "
        "for the same host, or have missing optional fields. Write a clean, "
        "well-typed Python function summarize_telemetry(records, window_ms=60000) "
        "that deduplicates by (host, timestamp), drops records with invalid "
        "negative latency, groups records into tumbling windows of window_ms, "
        "and computes per-host mean latency, p95 latency, max temperature, and "
        "whether any throttle bits were observed. Do not mutate the input list "
        "and avoid third-party dependencies.\n"
        "```python\ndef summarize_telemetry(records, window_ms=60000):\n"
    ),
}


def ssh_cmd(host, cmd, timeout=20):
    return subprocess.run(
        SSH + [HOSTS[host]["ssh"], cmd],
        text=True, capture_output=True, timeout=timeout, check=True,
    ).stdout


def read_cpu_and_health(host):
    out = ssh_cmd(
        host,
        "vcgencmd measure_temp; vcgencmd get_throttled; "
        "awk '/MemAvailable:|SwapTotal:|SwapFree:/ {print $1, $2}' /proc/meminfo; "
        "head -1 /proc/stat",
    )
    lines = out.strip().splitlines()
    temp = float(lines[0].split("=")[1].split("'")[0])
    throttle = int(lines[1].split("=")[1], 16)
    mem = {}
    for ln in lines[2:5]:
        k, v = ln.split()
        mem[k.rstrip(":")] = int(v)
    cpu_parts = [int(x) for x in lines[5].split()[1:]]
    idle = cpu_parts[3] + (cpu_parts[4] if len(cpu_parts) > 4 else 0)
    total = sum(cpu_parts)
    swap_used = mem["SwapTotal"] - mem["SwapFree"]
    if temp >= 80.0 or (throttle & 0xF) or mem["MemAvailable"] < 524288:
        raise RuntimeError(
            f"UNSAFE HEALTH on {host}: temp={temp}C throttle={hex(throttle)} "
            f"avail_kib={mem['MemAvailable']}"
        )
    return {
        "temp_c": temp,
        "throttle": hex(throttle),
        "avail_kib": mem["MemAvailable"],
        "swap_kib": swap_used,
        "cpu_idle": idle,
        "cpu_total": total,
    }


def cpu_pct(before, after):
    dt = after["cpu_total"] - before["cpu_total"]
    di = after["cpu_idle"] - before["cpu_idle"]
    if dt <= 0:
        return 0.0
    return 100.0 * (dt - di) / dt


def spawn_worker(host, layers, embed, head, ctrl_port, data_port=None,
                 next_ep=None, max_slots=4, max_pos=512, name="w"):
    h = HOSTS[host]
    cmd_parts = [
        "OMP_NUM_THREADS=4",
        h["worker"],
        "--model-dir", h["model"],
        "--model-config", "qwen2_5_coder_7b",
        "--layers", layers,
        "--listen", f"0.0.0.0:{ctrl_port}",
        "--max-pos", str(max_pos),
        "--max-slots", str(max_slots),
        "--threads", "4",
        "--name", name,
    ]
    if embed:
        cmd_parts.append("--embed")
    if head:
        cmd_parts.append("--head")
    if data_port is not None:
        cmd_parts.extend(["--data-listen", f"0.0.0.0:{data_port}"])
    if next_ep is not None:
        cmd_parts.extend(["--next", next_ep])
    remote_cmd = " ".join(cmd_parts)
    return subprocess.Popen(
        SSH + [h["ssh"], remote_cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def parse_scheduler_output(stdout):
    reqs = {}
    summary = None
    for line in stdout.splitlines():
        if line.startswith("REQ "):
            fields = dict(tok.split("=", 1) for tok in line.split()[1:])
            rid = int(fields["id"])
            reqs[rid] = {
                "replica": int(fields["replica"]),
                "slot": int(fields["slot"]),
                "prompt_len": int(fields["prompt_len"]),
                "gen_len": int(fields["gen_len"]),
                "arrive_ms": float(fields["arrive_ms"]),
                "queue_ms": float(fields["queue_ms"]),
                "ttft_ms": float(fields["ttft_ms"]),
                "tpot_ms": float(fields["tpot_ms"]),
                "complete_ms": float(fields["complete_ms"]),
                "tokens": [int(x) for x in fields["tokens"].split(",") if x],
            }
        elif line.startswith("SUMMARY "):
            summary = dict(tok.split("=", 1) for tok in line.split()[1:])
    return reqs, summary


def run_scenario(name, use_two_replicas, max_active_slots, prefill_chunk,
                 max_batch_tokens, policy, request_rows, base_port):
    print(f"\n==================== SCENARIO: {name} ====================", flush=True)
    active_hosts = ["rpi5d", "rpi58"] + (["rpi4-4", "rpi5b"] if use_two_replicas else [])
    pre = {h: read_cpu_and_health(h) for h in active_hosts}
    for h, st in pre.items():
        print(f"PRE_HEALTH {h} temp_c={st['temp_c']} throttle={st['throttle']} "
              f"avail_kib={st['avail_kib']} swap_kib={st['swap_kib']}", flush=True)

    workers = []
    replica_args = []
    try:
        # Replica 0: rpi5d (0:14) -> rpi58 (14:28)
        r0_c0, r0_c1, r0_d1 = base_port, base_port + 1, base_port + 2
        workers.append((
            "rpi58",
            spawn_worker("rpi58", "14:28", False, True, r0_c1, data_port=r0_d1,
                         max_slots=max(2, max_active_slots), name=f"{name}_r0s1"),
        ))
        workers.append((
            "rpi5d",
            spawn_worker("rpi5d", "0:14", True, False, r0_c0,
                         next_ep=f"{HOSTS['rpi58']['ip']}:{r0_d1}",
                         max_slots=max(2, max_active_slots), name=f"{name}_r0s0"),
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
                             max_slots=max(2, max_active_slots), name=f"{name}_r1s1"),
            ))
            workers.append((
                "rpi4-4",
                spawn_worker("rpi4-4", "0:14", True, False, r1_c0,
                             next_ep=f"{HOSTS['rpi5b']['ip']}:{r1_d1}",
                             max_slots=max(2, max_active_slots), name=f"{name}_r1s0"),
            ))
            replica_args.extend([
                "--replica",
                f"{HOSTS['rpi4-4']['ip']}:{r1_c0},{HOSTS['rpi5b']['ip']}:{r1_c1}",
            ])

        # Write workload file on rpi4-4 (where scheduler runs).
        workload_text = "\n".join(request_rows) + "\n"
        remote_req = f"/tmp/multiseq_req_{name}.txt"
        subprocess.run(
            SSH + [HOSTS["rpi4-4"]["ssh"], f"cat > {remote_req}"],
            input=workload_text, text=True, check=True, timeout=15,
        )

        # Wait for workers to load mmap weights and start listening.
        time.sleep(2.5)
        for wname, proc in workers:
            if proc.poll() is not None:
                _, err = proc.communicate(timeout=5)
                raise RuntimeError(f"Worker {wname} exited early ({proc.returncode}): {err}")

        # Capture CPU snapshot right before scheduler starts.
        cpu_before = {h: read_cpu_and_health(h) for h in active_hosts}

        sched_cmd = " ".join([
            HOSTS["rpi4-4"]["scheduler"],
            *replica_args,
            "--requests", remote_req,
            "--max-active-slots", str(max_active_slots),
            "--prefill-chunk", str(prefill_chunk),
            "--max-batch-tokens", str(max_batch_tokens),
            "--policy", policy,
        ])
        res = subprocess.run(
            SSH + [HOSTS["rpi4-4"]["ssh"], sched_cmd],
            text=True, capture_output=True, timeout=300, check=True,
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
    tok = Tokenizer.from_file(TOKENIZER_PATH)
    encoded = {k: tok.encode(v).ids for k, v in PROMPTS.items()}
    for k, ids in encoded.items():
        print(f"PROMPT {k} len={len(ids)}", flush=True)

    max_tok = 32

    def row(rid, arrive_ms, key):
        return f"{rid} {arrive_ms} {max_tok} {EOS_TOKEN} " + " ".join(map(str, encoded[key]))

    scenarios = [
        ("1req_baseline", False, 1, 16, 16, "fifo", [row(0, 0, "p0")], 19100),
        ("2req_replicas_b1", True, 1, 16, 16, "fifo", [row(0, 0, "p0"), row(1, 0, "p1")], 19120),
        ("2req_cb_1rep_b2", False, 2, 16, 16, "fifo", [row(0, 0, "p0"), row(1, 0, "p1")], 19140),
        (
            "4req_replicas_b1", True, 1, 16, 16, "fifo",
            [row(0, 0, "p0"), row(1, 0, "p1"), row(2, 0, "p2"), row(3, 0, "p3")],
            19160,
        ),
        (
            "4req_cb_2rep_b2", True, 2, 16, 16, "fifo",
            [row(0, 0, "p0"), row(1, 0, "p1"), row(2, 0, "p2"), row(3, 0, "p3")],
            19180,
        ),
        (
            "mixed_serial_b1", False, 1, 16, 16, "fifo",
            [row(0, 0, "long"), row(1, 500, "short")],
            19200,
        ),
        (
            "mixed_cb_chunk16", False, 2, 16, 16, "fifo",
            [row(0, 0, "long"), row(1, 500, "short")],
            19220,
        ),
    ]

    all_reqs = {}
    all_summaries = {}
    for spec in scenarios:
        name = spec[0]
        reqs, summary = run_scenario(*spec)
        all_reqs[name] = reqs
        all_summaries[name] = summary

    # Token-ID parity verification against slots=1 references.
    print("\n==================== PARITY CHECKS ====================", flush=True)
    checks = [
        ("1req_baseline", 0, "2req_replicas_b1", 0),
        ("1req_baseline", 0, "2req_cb_1rep_b2", 0),
        ("2req_replicas_b1", 1, "2req_cb_1rep_b2", 1),
        ("4req_replicas_b1", 0, "4req_cb_2rep_b2", 0),
        ("4req_replicas_b1", 1, "4req_cb_2rep_b2", 1),
        ("4req_replicas_b1", 2, "4req_cb_2rep_b2", 2),
        ("4req_replicas_b1", 3, "4req_cb_2rep_b2", 3),
        ("mixed_serial_b1", 0, "mixed_cb_chunk16", 0),
        ("mixed_serial_b1", 1, "mixed_cb_chunk16", 1),
    ]
    for s_ref, r_ref, s_got, r_got in checks:
        t_ref = all_reqs[s_ref][r_ref]["tokens"]
        t_got = all_reqs[s_got][r_got]["tokens"]
        if t_ref != t_got:
            raise AssertionError(
                f"TOKEN PARITY FAIL {s_ref}[{r_ref}] vs {s_got}[{r_got}]:\n"
                f"  ref={t_ref}\n  got={t_got}"
            )
        print(f"PARITY OK {s_ref}[{r_ref}] == {s_got}[{r_got}] ({len(t_ref)} tokens)", flush=True)

    print("\nALL 7 SCENARIOS AND TOKEN-ID PARITY CHECKS PASSED", flush=True)


if __name__ == "__main__":
    main()
