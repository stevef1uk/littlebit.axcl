#!/usr/bin/env python3
"""Compare CPU-draft prefill modes with two independent HTTP replicas."""

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import cpu7b_batch_compare_20261211 as common
import cpu7b_replica_service_benchmark_20261211_2335 as short
from cpu7b_npu_draft_compare_20261211 import check_idle
from cpu7b_replica_sustained_20261212 import (
    Cluster, MAX_POS, PROMPTS, SafetyProbe, checked_batch,
)
from cpu7b_scaling_3_4_20261211_2234 import PI5B_WORKER, PI8C_MODEL, PI8C_WORKER


ROOT = "/home/stevef/dev/littlebit.axcl-replica-prefill-20261212-0950"
COORD = "/home/stevef/dev/littlebit.axcl/results/cpu7b_coord_pipelined_20261212_0928"
REFERENCE = Path("results/cpu7b_replica_sustained_20261212_0831.txt")


class PrefillCluster(Cluster):
    def __init__(self, probe, chunk):
        super().__init__(probe)
        self.chunk = chunk

    def start(self):
        stages = [
            ("rpi58", common.PROTO_TAIL_WORKER, common.TAIL, "14:28", "--head",
             "192.168.1.74:17971", "192.168.10.3:17972", ""),
            ("rpi5d", common.PROTO_WORKER, common.MODEL, "0:14", "--embed",
             "192.168.1.70:17970", "", "192.168.10.3:17972"),
            ("rpi5b", PI5B_WORKER, short.TAIL, "14:28", "--head",
             "192.168.1.63:18071", "192.168.1.63:18072", ""),
            ("rpi8c", PI8C_WORKER, PI8C_MODEL, "0:14", "--embed",
             "192.168.1.60:18070", "", "192.168.1.63:18072"),
        ]
        for host, worker, model, layers, ownership, control, data, downstream in stages:
            cmd = (f"env OMP_NUM_THREADS=4 {worker} --model-dir {model} "
                   f"--model-config qwen2_5_coder_7b --layers {layers} {ownership} "
                   f"--listen {control} --threads 4 --max-pos {MAX_POS} --name {host}")
            if data:
                cmd += f" --data-listen {data}"
            if downstream:
                cmd += f" --next {downstream}"
            process = self.probe.run_ssh(
                host, "echo $$; exec timeout --signal=TERM --kill-after=5 900 " + cmd)
            pid = int(self.probe.line(process))
            self.workers.append((host, pid, worker, process))
            self.probe.owned_processes.append((host, pid, worker))
            self.probe.active_processes.append((host, process))
        self.server = self.probe.run_ssh(
            "rpi8c", "echo $$; exec timeout --signal=TERM --kill-after=30 900 "
            f"env OMP_NUM_THREADS=2 /usr/bin/python3 -u {ROOT}/server/distributed_replicas_server.py "
            f"--host 127.0.0.1 --port 18082 --max-pos {MAX_POS} "
            f"--coordinator {COORD} --draft-model-dir {common.DRAFT} --draft-threads 2 "
            f"--prefill-chunk {self.chunk} "
            "--replica 192.168.1.70:17970,192.168.1.74:17971 "
            "--replica 192.168.1.60:18070,192.168.1.63:18071")
        self.server_pid = int(self.probe.line(self.server))
        self.probe.owned_processes.append(
            ("rpi8c", self.server_pid, "distributed_replicas_server.py"))
        self.probe.active_processes.append(("server", self.server))
        self.tunnel = subprocess.Popen(
            common.SSH + ["-N", "-o", "ExitOnForwardFailure=yes",
                          "-L", "127.0.0.1:18882:127.0.0.1:18082",
                          common.HOSTS["rpi8c"]], stderr=sys.stderr)
        self.probe.active_processes.append(("tunnel", self.tunnel))
        deadline = time.monotonic() + 180
        while True:
            if self.probe.abort.is_set():
                raise RuntimeError(f"health monitor: {self.probe.failure}")
            if self.server.poll() is not None or self.tunnel.poll() is not None:
                raise RuntimeError("server or SSH tunnel exited during startup")
            try:
                with urlopen(short.BASE + "/health", timeout=3) as response:
                    health = json.load(response)
                if health["worker"]["replicas"] != 2 or health["worker"]["max_context"] != MAX_POS:
                    raise RuntimeError(f"unexpected health response: {health}")
                common.emit("READY", self.chunk, json.dumps(health))
                return
            except (URLError, ConnectionResetError) as exc:
                if time.monotonic() >= deadline:
                    raise TimeoutError("service startup timed out") from exc
                time.sleep(1)


def references():
    result = {}
    for line in REFERENCE.read_text().splitlines():
        if line.startswith("WARMUP "):
            row = json.loads(line[7:])
            result[row["prompt"]] = row["text"]
    if set(result) != set(PROMPTS):
        raise RuntimeError("missing sustained-test warmup references")
    return result


def main():
    expected = references()
    check_idle()
    probe = SafetyProbe()
    probe.check_health()
    monitor = threading.Thread(target=probe.monitor, daemon=True)
    monitor.start()
    cluster = None
    try:
        for chunk in (0, 16):
            if probe.abort.is_set():
                raise RuntimeError(f"health monitor: {probe.failure}")
            cluster = PrefillCluster(probe, chunk)
            cluster.start()
            for index in ("warmup", "measured1", "measured2"):
                checked_batch(probe, 2, expected, f"{chunk}-{index}")
            cluster.shutdown()
            cluster.cleanup()
            cluster = None
        common.emit("PASS", "two replicas", "baseline and chunk 16")
    finally:
        try:
            if cluster is not None:
                cluster.cleanup()
        finally:
            probe.stop_monitor.set()
            monitor.join(timeout=60)
            if monitor.is_alive():
                raise RuntimeError("health monitor did not stop")
            probe.check_health()
            check_idle()
            if probe.abort.is_set():
                raise RuntimeError(f"health monitor: {probe.failure}")


if __name__ == "__main__":
    main()
