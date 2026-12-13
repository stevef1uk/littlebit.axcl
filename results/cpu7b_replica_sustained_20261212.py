#!/usr/bin/env python3
"""Monitored sustained load and controlled worker-failure probe."""

import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cpu7b_batch_compare_20261211 as common
import cpu7b_replica_service_benchmark_20261211_2335 as short
from cpu7b_long_coding_probe_20261211 import PROMPTS
from cpu7b_npu_draft_compare_20261211 import check_idle
from cpu7b_scaling_3_4_20261211_2234 import PI5B_WORKER, PI8C_MODEL, PI8C_WORKER, Probe


short.LIMIT = 96
short.PROMPTS = PROMPTS
TIMEOUT = 2100
MAX_POS = 512
RUN_SECONDS = 900


class SafetyProbe(Probe):
    def __init__(self):
        super().__init__()
        self.active_processes = []
        self.owned_processes = []

    def monitor(self):
        while not self.stop_monitor.wait(8):
            try:
                self.check_health()
                for name, process in list(self.active_processes):
                    if process.poll() is not None:
                        raise RuntimeError(f"{name} exited unexpectedly: {process.returncode}")
            except Exception as exc:
                self.failure = str(exc)
                self.abort.set()
                for host, pid, marker in list(self.owned_processes):
                    try:
                        signal_owned(host, pid, marker)
                    except (RuntimeError, subprocess.SubprocessError) as cleanup_exc:
                        self.failure += f"; cleanup: {cleanup_exc}"
                for process in self.processes:
                    if process.poll() is None:
                        process.terminate()
                return


def signal_owned(host, pid, marker):
    command = (
        f"if test -r /proc/{pid}/cmdline && "
        f"grep -zFq -- '{marker}' /proc/{pid}/cmdline; "
        f"then kill -TERM {pid}; else test ! -e /proc/{pid}; fi"
    )
    result = subprocess.run(
        common.SSH + [common.HOSTS[host], command],
        capture_output=True, text=True, timeout=20,
    )
    common.emit("SIGNAL", host, pid, result.returncode, result.stderr.strip())
    if result.returncode:
        raise RuntimeError(f"could not safely stop owned process {host}:{pid}")


class Cluster:
    def __init__(self, probe):
        self.probe = probe
        self.workers = []
        self.server = None
        self.server_pid = None
        self.tunnel = None
        self.stopped = False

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
                host, f"echo $$; exec timeout --signal=TERM --kill-after=5 {TIMEOUT} " + cmd)
            pid = int(self.probe.line(process))
            self.workers.append((host, pid, worker, process))
            self.probe.owned_processes.append((host, pid, worker))
            self.probe.active_processes.append((host, process))

        self.server = self.probe.run_ssh(
            "rpi8c", f"echo $$; exec timeout --signal=TERM --kill-after=30 {TIMEOUT} "
            f"env OMP_NUM_THREADS=2 /usr/bin/python3 -u {short.ROOT}/server/distributed_replicas_server.py "
            f"--host 127.0.0.1 --port 18082 --max-pos {MAX_POS} "
            f"--coordinator {common.COORD} --draft-model-dir {common.DRAFT} --draft-threads 2 "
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
                common.emit("READY", json.dumps(health))
                return
            except (URLError, ConnectionResetError) as exc:
                if time.monotonic() >= deadline:
                    raise TimeoutError("service startup timed out") from exc
                time.sleep(1)

    def shutdown(self, failed_hosts=()):
        self.probe.active_processes.clear()
        with urlopen(Request(short.BASE + "/shutdown", data=b"", method="POST"), timeout=60) as response:
            common.emit("SHUTDOWN", response.read().decode())
        if self.server.wait(timeout=60) != 0:
            raise RuntimeError("server did not exit cleanly")
        for host, pid, _, process in self.workers:
            rc = process.wait(timeout=30)
            common.emit("WORKER_EXIT", host, pid, rc)
            if rc and host not in failed_hosts:
                raise RuntimeError(f"{host} worker exit {rc}")
        self.stopped = True

    def cleanup(self):
        self.probe.active_processes.clear()
        errors = []
        if not self.stopped:
            targets = []
            if self.server_pid is not None:
                targets.append(("rpi8c", self.server_pid, "distributed_replicas_server.py"))
            targets.extend((host, pid, worker) for host, pid, worker, _ in self.workers)
            for host, pid, marker in targets:
                try:
                    signal_owned(host, pid, marker)
                except (RuntimeError, subprocess.SubprocessError) as exc:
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


def checked_batch(probe, count, references, index):
    barrier = threading.Barrier(count + 1)
    with ThreadPoolExecutor(max_workers=count) as executor:
        futures = [executor.submit(short.request, PROMPTS[i % len(PROMPTS)], barrier)
                   for i in range(count)]
        barrier.wait(timeout=30)
        rows = [future.result() for future in futures]
    if probe.abort.is_set():
        raise RuntimeError(f"health monitor: {probe.failure}")
    for row in rows:
        if row["text"] != references[row["prompt"]]:
            raise RuntimeError("output text differs from warmup")
    start = min(row["start"] for row in rows)
    first = min(row["first"] for row in rows)
    end = max(row["end"] for row in rows)
    tokens = sum(row["usage"]["completion_tokens"] for row in rows)
    post_first = sum(max(0, row["usage"]["completion_tokens"] - 1) for row in rows)
    common.emit("BATCH", index, json.dumps({
        "requests": rows, "wall_s": end - start,
        "output_tok_s_including_prefill": tokens / (end - start),
        "post_first_tok_s_generation_window": post_first / (end - first),
    }))


def health_status():
    try:
        with urlopen(short.BASE + "/health", timeout=10) as response:
            return response.status, json.load(response)
    except HTTPError as exc:
        return exc.code, json.loads(exc.read())


def failure_probe(cluster):
    host, pid, marker, process = next(row for row in cluster.workers if row[0] == "rpi5b")
    cluster.probe.active_processes = [
        row for row in cluster.probe.active_processes if row[0] not in ("rpi5b", "rpi8c")
    ]
    signal_owned(host, pid, marker)
    common.emit("INJECTED_WORKER_EXIT", host, process.wait(timeout=30))
    common.emit("HEALTH_AFTER_WORKER_EXIT", json.dumps(health_status()))
    for index in range(2):
        try:
            row = short.request(PROMPTS[index])
            common.emit("FAILURE_REQUEST_OK", index, json.dumps(row))
        except (RuntimeError, OSError, URLError) as exc:
            common.emit("FAILURE_REQUEST_ERROR", index, type(exc).__name__, str(exc))
    common.emit("HEALTH_AFTER_REQUESTS", json.dumps(health_status()))


def main():
    check_idle()
    probe = SafetyProbe()
    probe.check_health()
    monitor = threading.Thread(target=probe.monitor, daemon=True)
    monitor.start()
    cluster = Cluster(probe)
    try:
        cluster.start()
        references = {}
        for prompt in PROMPTS:
            result = short.request(prompt)
            references[prompt] = result["text"]
            common.emit("WARMUP", json.dumps(result))
        start = time.monotonic()
        index = 0
        while time.monotonic() - start < RUN_SECONDS:
            count = 3 if index == 2 else 4 if index == 4 else 2
            checked_batch(probe, count, references, index)
            index += 1
        common.emit("SUSTAINED_COMPLETE", "elapsed_s", time.monotonic() - start,
                    "batches", index)
        failure_probe(cluster)
        cluster.shutdown(failed_hosts=("rpi5b", "rpi8c"))
        cluster.cleanup()
        cluster = Cluster(probe)
        cluster.start()
        checked_batch(probe, 2, references, "recovery")
        cluster.shutdown()
        common.emit("PASS", "sustained load and manual restart recovery")
    finally:
        try:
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
