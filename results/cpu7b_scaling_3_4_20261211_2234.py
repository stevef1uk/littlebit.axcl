#!/usr/bin/env python3
"""Compare three- and four-Pi 7B greedy output to a recorded CPU reference."""

import argparse
import json
import subprocess
import threading
from pathlib import Path

import cpu7b_batch_compare_20261211 as common


common.HOSTS["rpi5b"] = "pi@192.168.10.2"
PI5B_WORKER = "/home/pi/dev/littlebit.axcl/cpu7b-scaling-worker-20261211-2234/littlebit-worker"
PI5B_MODEL = "/home/pi/dev/littlebit.axcl/cpu7b-scaling-shards-20261211-2234"
PI8C_WORKER = "/home/stevef/dev/littlebit.axcl-cpu-batch-proto-src-20261211-1507/build/littlebit-worker"
PI8C_MODEL = "/home/stevef/dev/littlebit.axcl/models/cpu_qwen7b_full_cpu_20261211_2208"
REFERENCE = Path("results/cpu7b_scaling_1_2_greedy_20261211_2206.txt")
ERROR_TERMS = ("under-voltage", "undervoltage", "over-temperature",
               "thermal thrott", "i/o error", "out of memory", "oom-kill")
ERROR_NVME = ("error", "timeout", "reset")


class Probe(common.Probe):
    def __init__(self):
        super().__init__()
        self.started = subprocess.run(
            ["date", "+%Y-%m-%d %H:%M:%S"], text=True, capture_output=True,
            check=True, timeout=10).stdout.strip()

    def check_health(self):
        super().check_health()
        for host, address in common.HOSTS.items():
            logs = subprocess.run(
                common.SSH + [address, f"journalctl -k --since '{self.started}' --no-pager -q"],
                text=True, capture_output=True, timeout=15, check=True).stdout
            errors = [line for line in logs.splitlines()
                      if any(term in line.lower() for term in ERROR_TERMS)
                      or ("nvme" in line.lower()
                          and any(term in line.lower() for term in ERROR_NVME))]
            if errors:
                raise RuntimeError(f"kernel errors on {host}: {errors}")


def recorded_references():
    rows = []
    for line in REFERENCE.read_text().splitlines():
        if line.startswith("REFERENCE "):
            rows.append(json.loads(line.removeprefix("REFERENCE ")))
    if len(rows) != len(common.CASES):
        raise RuntimeError("expected three reference cases")
    for row, (prompt, limit) in zip(rows, common.CASES):
        if row["prompt"] != prompt or len(row["tokens"]) != limit:
            raise RuntimeError("reference prompts or output lengths differ")
    return [row["tokens"] for row in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=int, choices=[3, 4], required=True)
    args = parser.parse_args()
    references = recorded_references()
    if args.targets == 3:
        stages = [
            ("rpi5d", common.PROTO_WORKER, common.MODEL, "0:9", "--embed",
             "192.168.1.70:17970", "", "192.168.10.2:17974"),
            ("rpi5b", PI5B_WORKER, PI5B_MODEL, "9:19", "",
             "192.168.1.63:17973", "192.168.10.2:17974", "192.168.10.3:17972"),
            ("rpi58", common.PROTO_TAIL_WORKER, common.TAIL, "19:28", "--head",
             "192.168.1.74:17971", "192.168.10.3:17972", ""),
        ]
    else:
        stages = [
            ("rpi5d", common.PROTO_WORKER, common.MODEL, "0:7", "--embed",
             "192.168.1.70:17970", "", "192.168.10.2:17974"),
            ("rpi5b", PI5B_WORKER, PI5B_MODEL, "7:14", "",
             "192.168.1.63:17973", "192.168.10.2:17974", "192.168.10.3:17972"),
            ("rpi58", common.PROTO_TAIL_WORKER, common.TAIL, "14:21", "",
             "192.168.1.74:17971", "192.168.10.3:17972", "192.168.1.60:17976"),
            ("rpi8c", PI8C_WORKER, PI8C_MODEL, "21:28", "--head",
             "192.168.1.60:17975", "192.168.1.60:17976", ""),
        ]

    common.emit("CONFIG", "targets", args.targets, "threads", 4, "max_pos", 64,
                "mode", "greedy", "stages", json.dumps(stages))
    probe = Probe()
    probe.check_health()
    monitor = threading.Thread(target=probe.monitor, daemon=True)
    monitor.start()
    try:
        for host, worker, model, layers, ownership, control, data, downstream in reversed(stages):
            command = (f"env OMP_NUM_THREADS=4 {worker} --model-dir {model} "
                       f"--model-config qwen2_5_coder_7b --layers {layers} "
                       f"{ownership} --listen {control} --threads 4 --max-pos 64 --name {host}")
            if data:
                command += f" --data-listen {data}"
            if downstream:
                command += f" --next {downstream}"
            probe.worker(host, command)

        controls = ",".join(stage[5] for stage in stages)
        coordinator = probe.run_ssh(
            "rpi8c", f"exec timeout 300 env OMP_NUM_THREADS=2 {common.COORD} "
            f"--serve --workers {controls} --max-pos 64")
        ready = json.loads(probe.until(coordinator, "READY ")[6:])
        if ready["mode"] != "greedy":
            raise RuntimeError(f"unexpected coordinator mode: {ready}")
        for index, ((prompt, limit), expected) in enumerate(zip(common.CASES, references)):
            tokens, stats = probe.generate(coordinator, prompt, limit)
            common.emit("CLUSTER", index, json.dumps({"prompt": prompt, "tokens": tokens,
                                                       "stats": stats}))
            if tokens != expected or stats["completion_tokens"] != len(tokens):
                raise RuntimeError(f"reference mismatch for case {index}")
        probe.send(coordinator, "QUIT")
        if probe.line(coordinator) != "BYE" or coordinator.wait(timeout=20) != 0:
            raise RuntimeError("coordinator did not exit cleanly")
        for host, pid, worker in probe.workers:
            rc = worker.wait(timeout=30)
            common.emit("WORKER_EXIT", host, pid, rc)
            if rc:
                raise RuntimeError(f"{host} worker exit {rc}")
        common.emit("PASS", "targets", args.targets, "cases", len(common.CASES))
    finally:
        probe.cleanup()
        monitor.join(timeout=60)
        probe.check_health()


if __name__ == "__main__":
    main()
