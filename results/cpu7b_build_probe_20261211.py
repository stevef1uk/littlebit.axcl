#!/usr/bin/env python3
"""Build a staged CPU prototype while monitoring the three Pis."""

import argparse
import importlib.util
import os
from pathlib import Path
import select
import sys
import threading


path = Path(__file__).with_name("cpu7b_network_probe_20261211.py")
spec = importlib.util.spec_from_file_location("cpu7b_probe", path)
if spec is None or spec.loader is None:
    raise RuntimeError(f"cannot load monitoring harness: {path}")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

SOURCES = {
    "rpi8c": "/home/stevef/dev/littlebit.axcl-cpu-batch-proto-src-20261211-1507",
    "rpi58": "/home/pi/dev/littlebit.axcl/cpu7b-batch-proto-src-20261211-1507",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("host", choices=SOURCES)
    args = parser.parse_args()
    source = SOURCES[args.host]
    build = source + "/build"
    command = (
        f"test ! -e {build} && "
        f"cmake -S {source} -B {build} -DCMAKE_BUILD_TYPE=Release "
        "-DLITTLEBIT_BUILD_AXCL=OFF -DLITTLEBIT_EXPERIMENTAL_BATCH=ON && "
        f"cmake --build {build} --parallel 2 && "
        f"ctest --test-dir {build} --output-on-failure"
    )
    probe = module.Probe()
    probe.check_health()
    monitor = threading.Thread(target=probe.monitor, daemon=True)
    monitor.start()
    try:
        proc = probe.worker(args.host, f"sh -c '{command}'")
        while True:
            if probe.abort.is_set():
                raise RuntimeError(f"health monitor: {probe.failure}")
            ready, _, _ = select.select([proc.stdout], [], [], 1)
            if ready:
                data = os.read(proc.stdout.fileno(), 4096)
                if not data:
                    break
                sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()
        rc = proc.wait(timeout=30)
        if rc != 0:
            raise RuntimeError(f"{args.host} build/test failed: {rc}")
        module.emit("BUILD_PASS", args.host)
    finally:
        probe.cleanup()
        monitor.join(timeout=30)
        probe.check_health()


if __name__ == "__main__":
    main()
