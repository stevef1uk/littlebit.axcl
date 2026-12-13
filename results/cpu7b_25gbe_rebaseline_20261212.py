#!/usr/bin/env python3
"""Repeat one four-Pi chunk sweep with additional network and I/O guards."""

import argparse
from collections import Counter
import json
import subprocess
import threading

import cpu7b_batch_compare_20261211 as common
from cpu7b_chunk_sweep_20261212 import ResourceProbe
from cpu7b_replica_sustained_20261212 import checked_batch
from cpu7b_two_replica_prefill_20261212 import references
from cpu7b_two_replica_wired_20261212 import WiredCluster


class GuardedProbe(ResourceProbe):
    def __init__(self):
        super().__init__()
        self.initial_link = {}
        self.initial_kernel = {}

    def check_health(self):
        super().check_health()
        command = (
            "set -e; cat /sys/class/net/eth1/speed "
            "/sys/class/net/eth1/device/../speed "
            "/sys/class/net/eth1/statistics/rx_errors "
            "/sys/class/net/eth1/statistics/tx_errors "
            "/sys/class/net/eth1/statistics/rx_dropped "
            "/sys/class/net/eth1/statistics/tx_dropped; "
            "vcgencmd get_throttled; journalctl -k -b -p err --no-pager -o cat"
        )
        for host in common.HOSTS:
            result = subprocess.run(
                common.SSH + [common.HOSTS[host], command],
                capture_output=True, text=True, timeout=20, check=True,
            )
            lines = result.stdout.splitlines()
            if len(lines) < 7 or not lines[6].startswith("throttled="):
                raise RuntimeError(f"invalid link or throttle status on {host}: {result.stdout!r}")
            speed, usb_speed, *counters = map(int, lines[:6])
            throttle = int(lines[6].split("=", 1)[1], 16)
            kernel_errors = Counter(lines[7:])
            if host not in self.initial_link:
                self.initial_link[host] = (tuple(counters), throttle)
                self.initial_kernel[host] = kernel_errors
            initial_counters, initial_throttle = self.initial_link[host]
            new_errors = kernel_errors - self.initial_kernel[host]
            common.emit("LINK_HEALTH", json.dumps({
                "host": host, "ethernet_mbps": speed, "usb_mbps": usb_speed,
                "rx_errors": counters[0], "tx_errors": counters[1],
                "rx_dropped": counters[2], "tx_dropped": counters[3],
                "throttle": hex(throttle), "new_kernel_errors": sum(new_errors.values()),
            }))
            if speed != 2500 or usb_speed != 5000:
                raise RuntimeError(f"unexpected Ethernet or USB link speed on {host}")
            if any(now != initial for now, initial in zip(counters, initial_counters)):
                raise RuntimeError(f"network error or drop counter changed on {host}")
            if throttle & ~initial_throttle:
                raise RuntimeError(f"new throttle or power event on {host}: {hex(throttle)}")
            if new_errors:
                raise RuntimeError(f"new kernel errors on {host}: {dict(new_errors)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk", required=True, type=int, choices=(8, 16, 32, 64))
    args = parser.parse_args()
    expected = references()
    probe = GuardedProbe()
    probe.check_health()
    monitor = threading.Thread(target=probe.monitor, daemon=True)
    monitor.start()
    cluster = None
    try:
        probe.phase = f"{args.chunk}-startup"
        cluster = WiredCluster(probe, args.chunk)
        cluster.start()
        probe.phase = f"{args.chunk}-warmup"
        checked_batch(probe, 2, expected, f"{args.chunk}-warmup")
        probe.phase = f"{args.chunk}-measured"
        for index in range(1, 11):
            checked_batch(probe, 2, expected, f"{args.chunk}-measured{index}")
        probe.phase = f"{args.chunk}-shutdown"
        cluster.shutdown()
        cluster.cleanup()
        cluster = None
        common.emit("PASS", "chunk", args.chunk, "measured_batches", 10)
    finally:
        probe.phase = None
        try:
            if cluster is not None:
                cluster.cleanup()
        finally:
            probe.stop_monitor.set()
            monitor.join(timeout=120)
            if monitor.is_alive():
                raise RuntimeError("health monitor did not stop")
            probe.check_health()
            if probe.abort.is_set():
                raise RuntimeError(f"health monitor: {probe.failure}")


if __name__ == "__main__":
    main()
