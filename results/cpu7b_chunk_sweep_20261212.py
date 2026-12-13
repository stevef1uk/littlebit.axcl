#!/usr/bin/env python3
"""Compare prefill chunks with host CPU and wired network sampling."""

import json
import subprocess
import threading
import time

import cpu7b_batch_compare_20261211 as common
from cpu7b_replica_sustained_20261212 import checked_batch
from cpu7b_two_replica_prefill_20261212 import references
from cpu7b_two_replica_wired_20261212 import WiredCluster, WiredSafetyProbe


CHUNKS = (16, 8, 32, 64)
MEASURED_BATCHES = 10


def resource_counters(host):
    command = "head -n 1 /proc/stat; grep -E '^ *eth1:' /proc/net/dev"
    before = time.monotonic()
    result = subprocess.run(
        common.SSH + [common.HOSTS[host], command],
        capture_output=True, text=True, timeout=15, check=True,
    )
    after = time.monotonic()
    lines = result.stdout.splitlines()
    if len(lines) != 2 or not lines[0].startswith("cpu "):
        raise RuntimeError(f"invalid resource counters on {host}: {result.stdout!r}")
    cpu = tuple(map(int, lines[0].split()[1:9]))
    name, raw = lines[1].split(":", 1)
    network = tuple(map(int, raw.split()))
    if name.strip() != "eth1" or len(cpu) != 8 or len(network) != 16:
        raise RuntimeError(f"invalid resource counter shape on {host}")
    return (before + after) / 2, cpu, network[0], network[8]


def resource_delta(previous, current):
    prev_time, prev_cpu, prev_rx, prev_tx = previous
    now, cpu, rx, tx = current
    ticks = [a - b for a, b in zip(cpu, prev_cpu)]
    elapsed = now - prev_time
    total = sum(ticks)
    idle = ticks[3] + ticks[4]
    if (elapsed <= 0 or any(value < 0 for value in ticks) or total <= 0
            or idle > total or rx < prev_rx or tx < prev_tx):
        raise RuntimeError("resource counters decreased or produced an invalid interval")
    return {
        "elapsed_s": elapsed,
        "cpu_busy_ticks": total - idle,
        "cpu_total_ticks": total,
        "rx_bytes": rx - prev_rx,
        "tx_bytes": tx - prev_tx,
    }


class ResourceProbe(WiredSafetyProbe):
    def __init__(self):
        super().__init__()
        self.phase = None
        self.previous = {}

    def check_health(self):
        super().check_health()
        for host in common.HOSTS:
            phase = self.phase
            current = resource_counters(host)
            if self.phase != phase:
                self.previous.pop(host, None)
                continue
            previous = self.previous.get(host)
            self.previous[host] = (phase, current)
            if phase is not None and previous is not None and previous[0] == phase:
                data = resource_delta(previous[1], current)
                common.emit("RESOURCE", json.dumps({
                    "host": host, "phase": phase, **data,
                }))


def main():
    expected = references()
    probe = ResourceProbe()
    probe.check_health()
    monitor = threading.Thread(target=probe.monitor, daemon=True)
    monitor.start()
    cluster = None
    try:
        for chunk in CHUNKS:
            if probe.abort.is_set():
                raise RuntimeError(f"health monitor: {probe.failure}")
            probe.phase = f"{chunk}-startup"
            cluster = WiredCluster(probe, chunk)
            cluster.start()
            probe.phase = f"{chunk}-warmup"
            checked_batch(probe, 2, expected, f"{chunk}-warmup")
            probe.phase = f"{chunk}-measured"
            for index in range(1, MEASURED_BATCHES + 1):
                checked_batch(probe, 2, expected, f"{chunk}-measured{index}")
            probe.phase = f"{chunk}-shutdown"
            cluster.shutdown()
            cluster.cleanup()
            cluster = None
        common.emit("PASS", "chunks", json.dumps(CHUNKS),
                    "measured_batches_per_chunk", MEASURED_BATCHES)
    except Exception as exc:
        common.emit("TEST_FAILURE", type(exc).__name__, str(exc))
        raise
    finally:
        probe.phase = None
        try:
            if cluster is not None:
                cluster.cleanup()
        finally:
            probe.stop_monitor.set()
            monitor.join(timeout=90)
            if monitor.is_alive():
                raise RuntimeError("health monitor did not stop")
            probe.check_health()
            if probe.abort.is_set():
                raise RuntimeError(f"health monitor: {probe.failure}")


if __name__ == "__main__":
    main()
