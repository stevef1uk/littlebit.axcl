#!/usr/bin/env python3
"""Exercise the isolated prefill experiment against existing CPU binaries."""

import argparse
import sys
from pathlib import Path

from test_distributed import Line, fail, free_ports, stop


ROOT = Path(__file__).resolve().parents[2]
PROTO = ROOT / "results/cpu7b_prefill_pipeline_proto_20261211.py"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", required=True)
    parser.add_argument("--model-dir", required=True)
    args = parser.parse_args()
    build = Path(args.build).resolve()
    model = str(Path(args.model_dir).resolve())
    prompts = [
        ([1, 2, 3], 5),
        (list(range(1, 9)), 6),
        (list(range(1, 14)), 5),
        (list(range(1, 32)), 3),
        (list(range(1, 14)), 5),
    ]
    base = ["--model-dir", model, "--threads", "1", "--max-pos", "32"]
    reference = Line([str(build / "littlebit-cpu"), "--serve"] + base, "reference")
    try:
        reference.until("READY ")
        expected = [reference.gen(count, ids)[0] for ids, count in prompts]
        for chunk in (0, 4, 8):
            ports = free_ports(5)
            workers = []
            coordinator = None
            try:
                for i, (begin, end) in enumerate(((0, 8), (8, 16), (16, 24))):
                    command = [str(build / "littlebit-worker")] + base + [
                        "--layers", f"{begin}:{end}",
                        "--listen", f"127.0.0.1:{ports[i]}",
                        "--name", f"test{i}",
                    ]
                    if i == 0:
                        command.append("--embed")
                    else:
                        command += ["--data-listen", f"127.0.0.1:{ports[2+i]}"]
                    if i == 2:
                        command.append("--head")
                    else:
                        command += ["--next", f"127.0.0.1:{ports[3+i]}"]
                    workers.append(Line(command, f"worker{i}"))
                coordinator = Line(
                    [sys.executable, str(PROTO), "--serve", "--max-pos", "32",
                     "--prefill-chunk", str(chunk),
                     "--workers", ",".join(f"127.0.0.1:{p}" for p in ports[:3])],
                    "prototype",
                )
                coordinator.until("READY ")
                for (ids, count), want in zip(prompts, expected):
                    actual, stats = coordinator.gen(count, ids)
                    if actual != want or stats["completion_tokens"] != len(actual):
                        fail(f"chunk {chunk}, prompt {ids}: {actual} != {want}")
                coordinator.send("GEN 0 1 2")
                if not coordinator.readline().startswith("ERROR"):
                    fail("invalid count accepted")
                coordinator.send("QUIT")
                if coordinator.readline() != "BYE" or coordinator.proc.wait(timeout=30):
                    fail("coordinator did not exit cleanly")
                coordinator = None
                for worker in workers:
                    if worker.proc.wait(timeout=30):
                        fail(f"{worker.name} failed")
                workers.clear()
                print(f"PASS chunk={chunk}: {len(prompts)} reference-matched requests")
            finally:
                if coordinator is not None:
                    stop(coordinator)
                for worker in workers:
                    if worker.proc.poll() is None:
                        worker.proc.terminate()
                    worker.proc.wait(timeout=30)
    finally:
        stop(reference)


if __name__ == "__main__":
    main()
