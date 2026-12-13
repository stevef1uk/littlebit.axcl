#!/usr/bin/env python3
"""Repeat the two-replica prefill comparison on four wired Pi 5 nodes."""

import json
import subprocess
import threading
import time
from urllib.error import URLError
from urllib.request import urlopen

import cpu7b_batch_compare_20261211 as common
import cpu7b_replica_service_benchmark_20261211_2335 as short
from cpu7b_replica_sustained_20261212 import (
    Cluster, MAX_POS, SafetyProbe, checked_batch, signal_owned,
)
from cpu7b_scaling_3_4_20261211_2234 import PI5B_WORKER
from cpu7b_two_replica_prefill_20261212 import references


common.HOSTS.clear()
common.HOSTS.update({
    "rpi5d": "stevef@192.168.10.6",
    "rpi58": "pi@192.168.10.3",
    "rpi4-4": "pi@192.168.10.4",
    "rpi5b": "pi@192.168.10.2",
})
ROOT = "/home/pi/dev/littlebit.axcl"
COORD = f"{ROOT}/bin/littlebit-coordinator-prefill-20261212"
DRAFT = f"{ROOT}/models/cpu_draft_05b_int4"
MODEL = f"{ROOT}/models/cpu_qwen7b_full_cpu_20261211_1422"


def boot_id(host):
    return subprocess.run(
        common.SSH + [common.HOSTS[host], "cat /proc/sys/kernel/random/boot_id"],
        text=True, capture_output=True, check=True, timeout=15,
    ).stdout.strip()


class WiredSafetyProbe(SafetyProbe):
    def __init__(self):
        super().__init__()
        self.boot_ids = {host: boot_id(host) for host in common.HOSTS}
        common.emit("BOOT_IDS", json.dumps(self.boot_ids))

    def check_health(self):
        super().check_health()
        for host, expected in self.boot_ids.items():
            observed = boot_id(host)
            if observed != expected:
                raise RuntimeError(f"boot ID changed on {host}: {expected} -> {observed}")

    def monitor(self):
        while not self.stop_monitor.wait(8):
            try:
                self.check_health()
                for name, process in list(self.active_processes):
                    if process.poll() is not None:
                        raise RuntimeError(f"{name} exited unexpectedly: {process.returncode}")
            except Exception as exc:
                self.failure = f"{type(exc).__name__}: {exc}"
                common.emit("MONITOR_FAILURE", self.failure)
                self.abort.set()
                for host, pid, marker in list(self.owned_processes):
                    try:
                        if boot_id(host) != self.boot_ids[host]:
                            common.emit("SKIP_SIGNAL_REBOOTED_HOST", host, pid)
                            continue
                        signal_owned(host, pid, marker)
                    except (RuntimeError, subprocess.SubprocessError, OSError) as cleanup_exc:
                        common.emit("MONITOR_CLEANUP_ERROR", host, pid, str(cleanup_exc))
                for process in self.processes:
                    if process.poll() is None:
                        process.terminate()
                return


class WiredCluster(Cluster):
    def __init__(self, probe, chunk):
        super().__init__(probe)
        self.chunk = chunk

    def start(self):
        stages = [
            ("rpi58", common.PROTO_TAIL_WORKER, common.TAIL, "14:28", "--head",
             "192.168.10.3:17971", "192.168.10.3:17972", ""),
            ("rpi5d", common.PROTO_WORKER, common.MODEL, "0:14", "--embed",
             "192.168.10.6:17970", "", "192.168.10.3:17972"),
            ("rpi5b", PI5B_WORKER, short.TAIL, "14:28", "--head",
             "192.168.10.2:18071", "192.168.10.2:18072", ""),
            ("rpi4-4", f"{ROOT}/bin/littlebit-worker-prefill-20261212", MODEL,
             "0:14", "--embed", "192.168.10.4:18070", "", "192.168.10.2:18072"),
        ]
        common.emit("CONFIG", "chunk", self.chunk, "stages", json.dumps(stages))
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
            "rpi4-4", "echo $$; exec timeout --signal=TERM --kill-after=30 900 "
            f"env OMP_NUM_THREADS=2 {ROOT}/.venv-cpu-service-20261212/bin/python -u "
            f"{ROOT}/server/distributed_replicas_server.py "
            f"--host 127.0.0.1 --port 18082 --max-pos {MAX_POS} "
            f"--coordinator {COORD} --draft-model-dir {DRAFT} --draft-threads 2 "
            f"--prefill-chunk {self.chunk} "
            "--replica 192.168.10.6:17970,192.168.10.3:17971 "
            "--replica 192.168.10.4:18070,192.168.10.2:18071")
        self.server_pid = int(self.probe.line(self.server))
        self.probe.owned_processes.append(
            ("rpi4-4", self.server_pid, "distributed_replicas_server.py"))
        self.probe.active_processes.append(("server", self.server))
        self.tunnel = subprocess.Popen(
            common.SSH + ["-N", "-o", "ExitOnForwardFailure=yes",
                          "-L", "127.0.0.1:18882:127.0.0.1:18082",
                          common.HOSTS["rpi4-4"]], stderr=subprocess.STDOUT)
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

    def cleanup(self):
        self.probe.active_processes.clear()
        errors = []
        if not self.stopped:
            targets = []
            if self.server_pid is not None:
                targets.append(("rpi4-4", self.server_pid, "distributed_replicas_server.py"))
            targets.extend((host, pid, worker) for host, pid, worker, _ in self.workers)
            for host, pid, marker in targets:
                try:
                    if boot_id(host) != self.probe.boot_ids[host]:
                        common.emit("SKIP_SIGNAL_REBOOTED_HOST", host, pid)
                        continue
                    signal_owned(host, pid, marker)
                except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
                    errors.append(str(exc))
        if self.tunnel is not None and self.tunnel.poll() is None:
            self.tunnel.terminate()
            self.tunnel.wait(timeout=20)
        for _, _, _, process in self.workers:
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=10)
                errors.append("worker SSH session did not exit after cleanup")
        if self.server is not None:
            try:
                self.server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.server.terminate()
                self.server.wait(timeout=10)
                errors.append("server SSH session did not exit after cleanup")
        self.probe.owned_processes.clear()
        if errors:
            raise RuntimeError("; ".join(errors))


def main():
    expected = references()
    probe = WiredSafetyProbe()
    probe.check_health()
    monitor = threading.Thread(target=probe.monitor, daemon=True)
    monitor.start()
    cluster = None
    try:
        for chunk in (0, 16):
            if probe.abort.is_set():
                raise RuntimeError(f"health monitor: {probe.failure}")
            cluster = WiredCluster(probe, chunk)
            cluster.start()
            for index in ("warmup", "measured1", "measured2"):
                checked_batch(probe, 2, expected, f"{chunk}-{index}")
            cluster.shutdown()
            cluster.cleanup()
            cluster = None
        common.emit("PASS", "two wired replicas", "baseline and chunk 16")
    except Exception as exc:
        common.emit("TEST_FAILURE", type(exc).__name__, str(exc))
        raise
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
            if probe.abort.is_set():
                raise RuntimeError(f"health monitor: {probe.failure}")


if __name__ == "__main__":
    main()
