#!/usr/bin/env python3
"""Benchmark the existing Pi 5 32B reference layer with one and four threads."""

import hashlib
from pathlib import Path
import re
import statistics
import subprocess

import numpy as np

import cpu7b_network_probe_20261211 as monitoring


ROOT = Path(__file__).resolve().parents[1]
HOST = "pi@192.168.10.3"
REMOTE_ROOT = "/home/pi/dev/littlebit-qwen32b-shard-20261211-1940"
BINARY = "/home/pi/dev/littlebit-tp-layer-20261211-2027/qwen32b-tp-central-20261211-2045"
LAYOUT = ((0, 4), (4, 1), (5, 1), (6, 1)) * 2
HIDDEN = 5120


def main():
    start = subprocess.run(monitoring.SSH + [HOST, "date", "+%s"],
                           capture_output=True, text=True, timeout=20, check=True).stdout.strip()
    initial_oom = None

    def health():
        nonlocal initial_oom
        temp, throttle, memory = monitoring.health("rpi58")
        stat = subprocess.run(monitoring.SSH + [HOST, "cat", "/proc/vmstat"],
                              capture_output=True, text=True, timeout=20, check=True)
        counters = {parts[0]: int(parts[1]) for line in stat.stdout.splitlines()
                    if len(parts := line.split()) == 2
                    and parts[0] in {"oom_kill", "pswpin", "pswpout", "pgmajfault"}}
        if len(counters) != 4:
            raise RuntimeError("missing Pi memory counters")
        if initial_oom is None:
            initial_oom = counters["oom_kill"]
        print(f"HEALTH rpi58 temp_c={temp} throttle={throttle:#x} "
              f"available_kib={memory['MemAvailable']} swap_free_kib={memory['SwapFree']} "
              f"oom_kill={counters['oom_kill']} pgmajfault={counters['pgmajfault']} "
              f"pswpin={counters['pswpin']} pswpout={counters['pswpout']}", flush=True)
        if (temp >= 80 or throttle & 0xF or memory["MemAvailable"] < 524288
                or memory["SwapFree"] < 262144 or counters["oom_kill"] != initial_oom):
            raise RuntimeError("unsafe Pi health")
        journal = subprocess.run(
            monitoring.SSH + [HOST, "journalctl", "-k", "-b", "--no-pager", "--since", f"@{start}"],
            capture_output=True, text=True, timeout=20, check=True,
        )
        if re.search(r"under.voltage|over.temp|thermal throttl|I/O error|nvme.*error",
                     journal.stdout, re.IGNORECASE):
            raise RuntimeError("new Pi power, thermal or I/O kernel event")

    health()
    layer_root = ROOT / "models/cpu_qwen32b_full_cpu_20261211_1933"
    files = sorted((layer_root / "layer_32").glob("*.bin"))
    if len(files) != 12:
        raise RuntimeError("expected 12 layer-32 files")
    sums = subprocess.run(["sha256sum", "--"] + [str(path.relative_to(layer_root)) for path in files],
                          cwd=layer_root, capture_output=True, timeout=120, check=True)
    subprocess.run(
        monitoring.SSH + [HOST, f"cd {REMOTE_ROOT} && sha256sum -c -"],
        input=sums.stdout,
        timeout=120, check=True,
    )
    health()

    expected_bytes = sum(batch for _, batch in LAYOUT) * HIDDEN * 4
    expected_hash = None
    samples = {1: [], 4: []}
    batch_samples = {1: [], 4: []}
    for trial, threads in enumerate((4, 1, 1, 4) * 4):
        run = subprocess.run(
            monitoring.SSH + [HOST, "timeout", "45", "env", f"OMP_NUM_THREADS={threads}",
                              f"OMP_THREAD_LIMIT={threads}", "OMP_DYNAMIC=FALSE",
                              BINARY, "reference", f"{REMOTE_ROOT}/layer_32"],
            capture_output=True, timeout=55, check=True,
        )
        if len(run.stdout) != expected_bytes:
            raise RuntimeError(f"trial {trial}: unexpected output byte count {len(run.stdout)}")
        values = np.frombuffer(run.stdout, dtype="<f4")
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"trial {trial}: non-finite layer output")
        if not np.array_equal(values[:len(values) // 2], values[len(values) // 2:]):
            raise RuntimeError(f"trial {trial}: reset did not reproduce layer outputs")
        digest = hashlib.sha256(run.stdout).hexdigest()
        if expected_hash is None:
            expected_hash = digest
        if digest != expected_hash:
            raise RuntimeError(f"trial {trial}: output differs across runs or thread counts")
        lines = run.stderr.decode().splitlines()
        parsed = []
        for line in lines:
            match = re.fullmatch(
                r"REFERENCE_STEP repeat=(\d+) pos=(\d+) batch=(\d+) ms=([0-9.eE+-]+)", line
            )
            if not match:
                raise RuntimeError(f"trial {trial}: unexpected probe output: {line}")
            repeat, pos, batch = map(int, match.group(1, 2, 3))
            elapsed = float(match.group(4))
            if repeat not in (0, 1) or not np.isfinite(elapsed) or elapsed <= 0:
                raise RuntimeError(f"trial {trial}: invalid timing: {line}")
            parsed.append((repeat, pos, batch, elapsed))
        if [(repeat, pos, batch) for repeat, pos, batch, _ in parsed] != [
            (i // 4, pos, batch) for i, (pos, batch) in enumerate(LAYOUT)
        ]:
            raise RuntimeError(f"trial {trial}: unexpected step sequence")
        for repeat, pos, batch, elapsed in parsed:
            (samples if batch == 1 else batch_samples)[threads].append(elapsed)
            print(f"SAMPLE trial={trial} threads={threads} repeat={repeat} "
                  f"pos={pos} batch={batch} ms={elapsed:.6f}", flush=True)
        print(f"OUTPUT trial={trial} sha256={digest} finite=true reset_equal=true", flush=True)
        health()

    for threads in (1, 4):
        for label, values in (("decode", samples[threads]), ("batch4", batch_samples[threads])):
            print(f"SUMMARY threads={threads} kind={label} count={len(values)} "
                  f"mean_ms={statistics.mean(values):.6f} "
                  f"median_ms={statistics.median(values):.6f} "
                  f"p95_ms={float(np.percentile(values, 95)):.6f} "
                  f"min_ms={min(values):.6f} max_ms={max(values):.6f}", flush=True)
    print("PASS layer outputs finite and bitwise equal across resets, runs and thread counts", flush=True)


if __name__ == "__main__":
    main()
