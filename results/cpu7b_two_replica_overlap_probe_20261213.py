#!/usr/bin/env python3
"""Health-guarded direct-protocol comparison of two CPU-draft replicas."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import statistics
import subprocess
import threading
import time

from tokenizers import Tokenizer

import cpu7b_batch_compare_20261211 as common
from cpu7b_25gbe_rebaseline_20261212 import GuardedProbe
from cpu7b_long_coding_probe_20261211 import PROMPTS
from cpu7b_replica_service_benchmark_20261211_2335 import TAIL
from cpu7b_replica_sustained_20261212 import signal_owned
from cpu7b_scaling_3_4_20261211_2234 import PI5B_WORKER
from cpu7b_two_replica_prefill_20261212 import references
from cpu7b_two_replica_wired_20261212 import DRAFT, MODEL, ROOT, boot_id


EXPERIMENT = f"{ROOT}/cpu7b-two-overlap-exp-20261213"
COORDINATOR = f"{EXPERIMENT}/cpu7b_two_replica_overlap_coord_20261213.py"
WORKERS = {
    "rpi5d": common.PROTO_WORKER,
    "rpi58": common.PROTO_TAIL_WORKER,
    "rpi4-4": f"{ROOT}/bin/littlebit-worker-prefill-20261212",
    "rpi5b": PI5B_WORKER,
}
ADDRESSES = {
    "rpi5d": "192.168.10.6",
    "rpi58": "192.168.10.3",
    "rpi4-4": "192.168.10.4",
    "rpi5b": "192.168.10.2",
}


def percentile95(values):
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def request(probe, coordinator, prompt, reference, tokenizer, barrier):
    barrier.wait(timeout=30)
    started = time.monotonic()
    probe.send(coordinator, "GEN 96 " + " ".join(map(str, prompt)))
    output = []
    first = None
    while True:
        line = probe.line(coordinator)
        if line.startswith("CHUNK "):
            ids = [int(token) for token in line.split()[1:]]
            if first is None and ids:
                first = time.monotonic()
            output.extend(ids)
        elif line.startswith("DONE "):
            stats = json.loads(line[5:])
            break
        elif line.startswith("ERROR"):
            raise RuntimeError(line)
    end = time.monotonic()
    if first is None or len(output) != 96 or stats["completion_tokens"] != 96:
        raise RuntimeError("missing first token or unexpected output length")
    if tokenizer.decode(output, skip_special_tokens=True) != reference:
        raise RuntimeError("output text differs from recorded reference")
    if not tokenizer.decode(output[:1], skip_special_tokens=True).rstrip("\ufffd"):
        raise RuntimeError("first token does not independently produce visible text")
    return {
        "start": started, "first": first, "end": end,
        "ttft_s": first - started, "latency_s": end - started,
        "decode_tok_s": (len(output) - 1) / stats["decode_seconds"],
        "prompt_tokens": len(prompt), "tokens": output, "stats": stats,
    }


def run_batch(probe, coordinators, prompts, expected, tokenizer, label):
    barrier = threading.Barrier(3)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(request, probe, coordinators[i], prompts[i],
                            expected[PROMPTS[i]], tokenizer, barrier)
            for i in range(2)
        ]
        barrier.wait(timeout=30)
        rows = [future.result() for future in futures]
    if probe.abort.is_set():
        raise RuntimeError(f"health monitor: {probe.failure}")
    wall = max(row["end"] for row in rows) - min(row["start"] for row in rows)
    batch = {"label": label, "requests": rows, "wall_s": wall,
             "output_tok_s_including_prefill": 192 / wall}
    common.emit("BATCH", json.dumps(batch))
    return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("serial", "overlap"))
    parser.add_argument("--draft-host", action="append", choices=tuple(WORKERS))
    parser.add_argument("--draft-affinity", action="append")
    args = parser.parse_args()
    draft_hosts = args.draft_host or ["rpi4-4", "rpi4-4"]
    affinities = args.draft_affinity or [None, None]
    if len(draft_hosts) != 2 or len(affinities) != 2:
        parser.error("specify two draft hosts and, if used, two affinity masks")
    if any(mask is not None and (not mask.isdecimal() or not 1 <= int(mask) <= 15)
           for mask in affinities):
        parser.error("affinity masks must be decimal integers from 1 to 15")

    tokenizer = Tokenizer.from_file("models/7b_original/tokenizer.json")
    prompts = [tokenizer.encode(text, add_special_tokens=True).ids for text in PROMPTS]
    expected = references()
    probe = GuardedProbe()
    probe.check_health()
    monitor = threading.Thread(target=probe.monitor, daemon=True)
    monitor.start()
    processes = []

    def start(host, marker, command):
        process = probe.run_ssh(
            host, "echo $$; exec timeout --signal=TERM --kill-after=5 1100 " + command
        )
        pid = int(probe.line(process))
        processes.append((host, pid, marker, process))
        probe.owned_processes.append((host, pid, marker))
        probe.active_processes.append((f"{host}:{pid}", process))
        return process

    try:
        common.emit("CONFIG", json.dumps({
            "mode": args.mode, "draft_hosts": draft_hosts, "draft_affinities": affinities,
            "target_threads": 4, "draft_threads": 2, "chunk": 16,
            "prompt_tokens": [len(prompt) for prompt in prompts], "completion_tokens": 96,
            "protocol": "direct SSH; first token streamed, remaining tokens buffered",
        }))
        stages = [
            ("rpi58", common.TAIL, "14:28", "--head", "192.168.10.3:17971",
             "--data-listen 192.168.10.3:17972"),
            ("rpi5d", common.MODEL, "0:14", "--embed", "192.168.10.6:17970",
             "--next 192.168.10.3:17972"),
            ("rpi5b", TAIL, "14:28", "--head", "192.168.10.2:18071",
             "--data-listen 192.168.10.2:18072"),
            ("rpi4-4", MODEL, "0:14", "--embed", "192.168.10.4:18070",
             "--next 192.168.10.2:18072"),
        ]
        for host, model, layers, ownership, address, extra in stages:
            worker = WORKERS[host]
            command = (
                f"env OMP_NUM_THREADS=4 {worker} --model-dir {model} "
                f"--model-config qwen2_5_coder_7b --layers {layers} {ownership} "
                f"--listen {address} --threads 4 --max-pos 512 --name {host} {extra}"
            )
            start(host, worker, command)

        draft_endpoints = []
        for index, (host, affinity) in enumerate(zip(draft_hosts, affinities)):
            address = "127.0.0.1" if host == "rpi4-4" else ADDRESSES[host]
            endpoint = f"{address}:{17975 + index}"
            draft_endpoints.append(endpoint)
            worker = WORKERS[host]
            model = common.DRAFT if host == "rpi5d" else DRAFT
            placement = f"taskset {int(affinity):x} " if affinity is not None else ""
            command = (
                f"env OMP_NUM_THREADS=2 {placement}{worker} --model-dir {model} "
                f"--model-config qwen2_5_coder_0_5b --layers 0:24 --embed --head "
                f"--listen {endpoint} --threads 2 --max-pos 512 --name draft{index}"
            )
            start(host, worker, command)

        coordinators = []
        for endpoints, draft_endpoint in zip(
                ("192.168.10.6:17970,192.168.10.3:17971",
                 "192.168.10.4:18070,192.168.10.2:18071"), draft_endpoints):
            command = (
                f"env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 "
                f"{ROOT}/.venv-cpu-service-20261212/bin/python -u {COORDINATOR} "
                f"--workers {endpoints} --draft-endpoint {draft_endpoint} --mode {args.mode}"
            )
            coordinator = start("rpi4-4", COORDINATOR, command)
            ready = json.loads(probe.until(coordinator, "READY ")[6:])
            if ready["max_context"] != 512:
                raise RuntimeError(f"unexpected coordinator context: {ready}")
            coordinators.append(coordinator)

        probe.phase = f"{args.mode}-warmup"
        run_batch(probe, coordinators, prompts, expected, tokenizer, "warmup")
        probe.phase = f"{args.mode}-measured"
        batches = [run_batch(probe, coordinators, prompts, expected, tokenizer, str(i))
                   for i in range(1, 11)]
        rows = [row for batch in batches for row in batch["requests"]]
        common.emit("SUMMARY", json.dumps({
            "mode": args.mode, "batches": len(batches),
            "output_tok_s_including_prefill": 1920 / sum(b["wall_s"] for b in batches),
            "decode_tok_s_mean": statistics.mean(row["decode_tok_s"] for row in rows),
            "decode_tok_s_by_request": [
                statistics.mean(batch["requests"][i]["decode_tok_s"] for batch in batches)
                for i in range(2)
            ],
            "ttft_s_mean": statistics.mean(row["ttft_s"] for row in rows),
            "ttft_s_p95": percentile95([row["ttft_s"] for row in rows]),
            "latency_s_mean": statistics.mean(row["latency_s"] for row in rows),
            "latency_s_p95": percentile95([row["latency_s"] for row in rows]),
            "target_prefill_s_mean": statistics.mean(
                row["stats"]["target_prefill_seconds"] for row in rows),
            "draft_prefill_s_mean": statistics.mean(
                row["stats"]["draft_prefill_seconds"] for row in rows),
            "prefill_wall_s_mean": statistics.mean(
                row["stats"]["prefill_wall_seconds"] for row in rows),
        }))
        probe.phase = f"{args.mode}-shutdown"
        probe.active_processes.clear()
        for coordinator in coordinators:
            probe.send(coordinator, "QUIT")
        for coordinator in coordinators:
            if probe.line(coordinator) != "BYE" or coordinator.wait(timeout=60):
                raise RuntimeError("coordinator did not exit cleanly")
        for host, pid, _, process in processes[:-2]:
            rc = process.wait(timeout=60)
            common.emit("WORKER_EXIT", host, pid, rc)
            if rc:
                raise RuntimeError(f"worker {host}:{pid} exited {rc}")
        common.emit("PASS", args.mode, "measured_batches", len(batches))
    finally:
        probe.phase = None
        probe.active_processes.clear()
        errors = []
        for host, pid, marker, process in reversed(processes):
            if process.poll() is None:
                try:
                    if boot_id(host) != probe.boot_ids[host]:
                        raise RuntimeError(f"boot ID changed on {host}; not signalling {pid}")
                    signal_owned(host, pid, marker)
                except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
                    errors.append(str(exc))
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=10)
                errors.append(f"{host}:{pid} SSH did not exit after cleanup")
        probe.owned_processes.clear()
        probe.stop_monitor.set()
        monitor.join(timeout=120)
        if monitor.is_alive():
            errors.append("health monitor did not stop")
        probe.check_health()
        if probe.abort.is_set():
            errors.append(f"health monitor: {probe.failure}")
        if errors:
            raise RuntimeError("; ".join(errors))


if __name__ == "__main__":
    main()
