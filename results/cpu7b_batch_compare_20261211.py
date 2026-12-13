#!/usr/bin/env python3
"""Bounded three-host CPU 7B parity probe; stop on host-health failures."""

import argparse
import json
import os
import select
import subprocess
import sys
import threading
import time


HOSTS = {
    "rpi5d": "stevef@192.168.1.70",
    "rpi58": "pi@192.168.10.3",
    "rpi8c": "stevef@192.168.1.60",
}
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
       "-o", "ConnectTimeout=8"]
ROOT = "/home/stevef/dev/littlebit.axcl-7b-cpu-binaries-20261211-1428"
MODEL = "/home/stevef/dev/littlebit.axcl/models/cpu_qwen7b_full_cpu_20261211_1422"
TAIL = "/home/pi/dev/littlebit.axcl/cpu7b-stage1-20261211-1441"
TAIL_WORKER = "/home/pi/dev/littlebit.axcl/cpu7b-build-src-20261211-1441/build-cpu-rpi58/littlebit-worker"
PROTO_WORKER = "/home/stevef/dev/littlebit.axcl-7b-batch-proto-bin-20261211-1507/littlebit-worker"
PROTO_TAIL_WORKER = "/home/pi/dev/littlebit.axcl/cpu7b-batch-proto-src-20261211-1507/build/littlebit-worker"
COORD = "/home/stevef/dev/littlebit.axcl-cpu-build-20261211-1428/build-cpu-only/littlebit-coordinator"
DRAFT = "/home/stevef/dev/littlebit.axcl/models/cpu_draft_05b_int4"
CASES = [
    ([9707, 1879, 374, 264, 10950, 17847, 13], 24),
    ([1, 2, 3, 4, 5, 6, 7, 8], 24),
    ([9707, 1879, 374, 264, 10950, 17847, 13], 24),
]
BOUNDARY_CASES = [
    ([1, 2, 3, 4, 5, 6, 7, 8], 5),
    ([10, 11, 12], 3),
    ([9707, 1879, 374, 264, 10950, 17847, 13], 8),
    ([10, 11, 12], 3),
    (list(range(1, 16)), 4),
]


def emit(*values):
    print(*values, flush=True)


def health(host):
    result = subprocess.run(
        SSH + [HOSTS[host], "vcgencmd measure_temp; vcgencmd get_throttled; "
               "awk '/MemAvailable:|SwapTotal:|SwapFree:/ {print $1, $2}' /proc/meminfo"],
        text=True, capture_output=True, timeout=15, check=True,
    )
    lines = result.stdout.splitlines()
    temp = float(lines[0].split("=")[1].split("'")[0])
    throttle = int(lines[1].split("=")[1], 16)
    memory = {line.split()[0].rstrip(":"): int(line.split()[1])
              for line in lines[2:]}
    return temp, throttle, memory


class Probe:
    def __init__(self):
        self.abort = threading.Event()
        self.stop_monitor = threading.Event()
        self.failure = None
        self.processes = []
        self.workers = []
        self.initial_swap = {}

    def check_health(self):
        for host in HOSTS:
            temp, throttle, mem = health(host)
            swap = mem["SwapTotal"] - mem["SwapFree"]
            if host not in self.initial_swap:
                self.initial_swap[host] = swap
            emit("HEALTH", host, "temp_c", temp, "throttle", hex(throttle),
                 "available_kib", mem["MemAvailable"], "swap_used_kib", swap)
            if (temp >= 80 or throttle & 0xF or mem["MemAvailable"] < 524288
                    or swap - self.initial_swap[host] > 262144):
                raise RuntimeError(f"unsafe health reading on {host}")

    def monitor(self):
        while not self.stop_monitor.wait(8):
            try:
                self.check_health()
            except Exception as exc:
                self.failure = str(exc)
                self.abort.set()
                for proc in self.processes:
                    if proc.poll() is None:
                        proc.terminate()
                return

    def run_ssh(self, host, command):
        proc = subprocess.Popen(
            SSH + [HOSTS[host], command], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=sys.stderr, bufsize=0,
        )
        self.processes.append(proc)
        return proc

    def line(self, proc):
        buf = bytearray()
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if self.abort.is_set():
                raise RuntimeError("health monitor: " + str(self.failure))
            ready, _, _ = select.select([proc.stdout], [], [], 1)
            if ready:
                char = os.read(proc.stdout.fileno(), 1)
                if not char:
                    raise RuntimeError(f"process closed stdout (rc={proc.poll()})")
                if char == b"\n":
                    line = buf.decode()
                    emit("LINE", line)
                    return line
                buf.extend(char)
        raise TimeoutError("timed out waiting for protocol line")

    def send(self, proc, text):
        proc.stdin.write((text + "\n").encode())
        proc.stdin.flush()

    def until(self, proc, prefix):
        while True:
            line = self.line(proc)
            if line.startswith("ERROR"):
                raise RuntimeError(line)
            if line.startswith(prefix):
                return line

    def generate(self, proc, prompt, count):
        self.send(proc, f"GEN {count} " + " ".join(map(str, prompt)))
        tokens = []
        while True:
            line = self.line(proc)
            if line.startswith("CHUNK "):
                tokens.extend(int(x) for x in line.split()[1:])
            elif line.startswith("DONE "):
                if any(token < 0 or token > 151664 for token in tokens):
                    raise RuntimeError(f"generated ID outside tokenizer vocabulary: {tokens}")
                return tokens, json.loads(line[5:])
            elif line.startswith("ERROR"):
                raise RuntimeError(line)

    def worker(self, host, command):
        proc = self.run_ssh(host, "echo $$; exec timeout --signal=TERM --kill-after=5 300 " + command)
        pid = int(self.line(proc))
        self.workers.append((host, pid, proc))
        return proc

    def cleanup(self):
        self.stop_monitor.set()
        for host, pid, proc in self.workers:
            if proc.poll() is None:
                result = subprocess.run(
                    SSH + [HOSTS[host], f"kill -TERM {pid}"], text=True,
                    capture_output=True, timeout=15,
                )
                emit("CLEANUP", host, pid, "kill_rc", result.returncode,
                     result.stderr.strip())
        for proc in self.processes:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speculative", action="store_true")
    parser.add_argument("--threads", type=int, choices=[2, 4], default=2)
    parser.add_argument("--variant", choices=["baseline", "prototype"], required=True)
    parser.add_argument("--boundary", action="store_true")
    args = parser.parse_args()
    cases = BOUNDARY_CASES if args.boundary else CASES
    max_pos = 16 if args.boundary else 64
    worker = PROTO_WORKER if args.variant == "prototype" else ROOT + "/littlebit-worker"
    tail_worker = PROTO_TAIL_WORKER if args.variant == "prototype" else TAIL_WORKER
    omp = f"env OMP_NUM_THREADS={args.threads}"
    emit("CONFIG", args.variant, "target_threads", args.threads,
         "max_pos", max_pos, "speculative", args.speculative)
    probe = Probe()
    probe.check_health()
    monitor = threading.Thread(target=probe.monitor, daemon=True)
    monitor.start()
    try:
        ref = probe.run_ssh(
            "rpi5d",
            f"exec timeout 300 {omp} {ROOT}/littlebit-cpu --serve --model-dir {MODEL} "
            f"--model-config qwen2_5_coder_7b --threads {args.threads} --max-pos {max_pos}",
        )
        probe.until(ref, "READY ")
        references = []
        for prompt, count in cases:
            tokens, stats = probe.generate(ref, prompt, count)
            references.append(tokens)
            emit("REFERENCE", json.dumps({"prompt": prompt, "tokens": tokens, "stats": stats}))
        probe.send(ref, "QUIT")
        if probe.line(ref) != "BYE" or ref.wait(timeout=20) != 0:
            raise RuntimeError("reference did not exit cleanly")

        probe.worker(
            "rpi58", f"{omp} {tail_worker} --model-dir {TAIL} "
            "--model-config qwen2_5_coder_7b --layers 14:28 --head "
            "--listen 192.168.1.74:17971 --data-listen 192.168.10.3:17972 "
            f"--threads {args.threads} --max-pos {max_pos} --name rpi58",
        )
        probe.worker(
            "rpi5d", f"{omp} {worker} --model-dir {MODEL} "
            "--model-config qwen2_5_coder_7b --layers 0:14 --embed "
            "--listen 192.168.1.70:17970 --next 192.168.10.3:17972 "
            f"--threads {args.threads} --max-pos {max_pos} --name rpi5d",
        )
        command = (f"exec timeout 300 env OMP_NUM_THREADS=2 {COORD} --serve --workers "
                   f"192.168.1.70:17970,192.168.1.74:17971 --max-pos {max_pos}")
        if args.speculative:
            command += f" --draft-model-dir {DRAFT} --draft-threads 2"
        cluster = probe.run_ssh("rpi8c", command)
        ready = json.loads(probe.until(cluster, "READY ")[6:])
        if ready["mode"] != ("speculative" if args.speculative else "greedy"):
            raise RuntimeError(f"unexpected coordinator mode: {ready}")
        for (prompt, count), expected in zip(cases, references):
            tokens, stats = probe.generate(cluster, prompt, count)
            emit("CLUSTER", json.dumps({"prompt": prompt, "tokens": tokens, "stats": stats}))
            if tokens != expected:
                raise RuntimeError(f"token mismatch for {prompt}: {tokens} != {expected}")
            if stats["completion_tokens"] != len(tokens):
                raise RuntimeError("completion-token count mismatch")
        probe.send(cluster, "QUIT")
        if probe.line(cluster) != "BYE" or cluster.wait(timeout=20) != 0:
            raise RuntimeError("coordinator did not exit cleanly")
        for host, pid, worker in probe.workers:
            rc = worker.wait(timeout=30)
            emit("WORKER_EXIT", host, pid, rc)
            if rc != 0:
                raise RuntimeError(f"{host} worker exit {rc}")
        emit("PASS", args.variant, "speculative" if args.speculative else "greedy",
             "cases", len(cases))
    finally:
        probe.cleanup()
        monitor.join(timeout=30)
        probe.check_health()


if __name__ == "__main__":
    main()
