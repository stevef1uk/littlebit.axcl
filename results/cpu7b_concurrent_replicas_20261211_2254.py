#!/usr/bin/env python3
"""Compare serial and simultaneous requests using isolated 7B pipeline replicas."""

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cpu7b_batch_compare_20261211 as common
from cpu7b_scaling_3_4_20261211_2234 import (
    PI5B_MODEL,
    PI5B_WORKER,
    Probe,
    recorded_references,
)


def run_request(probe, coordinator, prompt, limit, expected, barrier=None):
    if barrier is not None:
        barrier.wait(timeout=30)
    start = time.monotonic()
    probe.send(coordinator, f"GEN {limit} " + " ".join(map(str, prompt)))
    tokens = []
    first = None
    while True:
        line = probe.line(coordinator)
        if line.startswith("CHUNK "):
            if first is None:
                first = time.monotonic()
            tokens.extend(int(x) for x in line.split()[1:])
        elif line.startswith("DONE "):
            end = time.monotonic()
            stats = json.loads(line[5:])
            if tokens != expected or stats["completion_tokens"] != len(tokens):
                raise RuntimeError(f"reference mismatch: {tokens} != {expected}")
            if first is None:
                raise RuntimeError("request returned no tokens")
            return {"tokens": tokens, "stats": stats, "start": start, "end": end,
                    "first_token_s": first - start, "latency_s": end - start}
        elif line.startswith("ERROR"):
            raise RuntimeError(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["serial2", "serial4", "parallel2"], required=True)
    args = parser.parse_args()
    parallel = args.mode == "parallel2"
    threads = 4 if args.mode == "serial4" else 2
    replicas = 2 if parallel else 1
    references = recorded_references()[:2]
    cases = common.CASES[:2]
    common.emit("CONFIG", args.mode, "replicas", replicas, "threads_per_replica", threads,
                "targets", "rpi5d/rpi5b/rpi58", "splits", "9/10/9",
                "max_pos", 64, "warmup_per_replica", 1, "pairs", 2)

    probe = Probe()
    probe.check_health()
    monitor = threading.Thread(target=probe.monitor, daemon=True)
    monitor.start()
    coordinators = []
    try:
        layouts = []
        for replica in range(replicas):
            offset = 100 * replica
            stages = [
                ("rpi5d", common.PROTO_WORKER, common.MODEL, "0:9", "--embed",
                 f"192.168.1.70:{17970 + offset}", "", f"192.168.10.2:{17974 + offset}"),
                ("rpi5b", PI5B_WORKER, PI5B_MODEL, "9:19", "",
                 f"192.168.1.63:{17973 + offset}", f"192.168.10.2:{17974 + offset}",
                 f"192.168.10.3:{17972 + offset}"),
                ("rpi58", common.PROTO_TAIL_WORKER, common.TAIL, "19:28", "--head",
                 f"192.168.1.74:{17971 + offset}", f"192.168.10.3:{17972 + offset}", ""),
            ]
            layouts.append(stages)
            for host, worker, model, layers, ownership, control, data, downstream in reversed(stages):
                command = (f"env OMP_NUM_THREADS={threads} {worker} --model-dir {model} "
                           f"--model-config qwen2_5_coder_7b --layers {layers} "
                           f"{ownership} --listen {control} --threads {threads} "
                           f"--max-pos 64 --name {host}-replica{replica}")
                if data:
                    command += f" --data-listen {data}"
                if downstream:
                    command += f" --next {downstream}"
                probe.worker(host, command)

        for stages in layouts:
            controls = ",".join(stage[5] for stage in stages)
            coordinator = probe.run_ssh(
                "rpi8c", f"exec timeout 300 env OMP_NUM_THREADS=2 {common.COORD} "
                f"--serve --workers {controls} --max-pos 64")
            ready = json.loads(probe.until(coordinator, "READY ")[6:])
            if ready["mode"] != "greedy":
                raise RuntimeError(f"unexpected coordinator mode: {ready}")
            coordinators.append(coordinator)

        for replica, coordinator in enumerate(coordinators):
            warm = run_request(probe, coordinator, *cases[0], references[0])
            common.emit("WARMUP", replica, json.dumps(warm))

        for pair, order in enumerate(((0, 1), (1, 0))):
            if parallel:
                barrier = threading.Barrier(3)
                with ThreadPoolExecutor(max_workers=2) as executor:
                    futures = [
                        executor.submit(run_request, probe, coordinators[i], *cases[index],
                                        references[index], barrier)
                        for i, index in enumerate(order)
                    ]
                    barrier.wait(timeout=30)
                    requests = [future.result() for future in futures]
                start = min(request["start"] for request in requests)
                end = max(request["end"] for request in requests)
                overlap = min(request["end"] for request in requests) - max(
                    request["start"] for request in requests)
                if overlap <= 0:
                    raise RuntimeError("requests did not overlap")
            else:
                start = time.monotonic()
                requests = [run_request(probe, coordinators[0], *cases[index], references[index])
                            for index in order]
                end = time.monotonic()
                overlap = 0.0
            wall = end - start
            total_tokens = sum(len(request["tokens"]) for request in requests)
            common.emit("PAIR", pair, json.dumps({
                "order": order, "requests": requests, "wall_s": wall,
                "overlap_s": overlap, "output_tokens": total_tokens,
                "aggregate_tokens_per_s_including_prefill": total_tokens / wall,
            }))

        for coordinator in coordinators:
            probe.send(coordinator, "QUIT")
            if probe.line(coordinator) != "BYE" or coordinator.wait(timeout=20) != 0:
                raise RuntimeError("coordinator did not exit cleanly")
        for host, pid, worker in probe.workers:
            rc = worker.wait(timeout=30)
            common.emit("WORKER_EXIT", host, pid, rc)
            if rc:
                raise RuntimeError(f"{host} worker exit {rc}")
        common.emit("PASS", args.mode, "pairs", 2, "replicas", replicas)
    finally:
        probe.cleanup()
        monitor.join(timeout=60)
        probe.check_health()


if __name__ == "__main__":
    main()
