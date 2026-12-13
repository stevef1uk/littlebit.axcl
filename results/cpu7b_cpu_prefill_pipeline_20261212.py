#!/usr/bin/env python3
"""Compare native CPU-draft prefill modes against recorded 7B token IDs."""

import argparse
import json
import subprocess
import threading
from pathlib import Path

import cpu7b_batch_compare_20261211 as common
from cpu7b_npu_draft_compare_20261211 import check_idle
from cpu7b_replica_sustained_20261212 import SafetyProbe, signal_owned


COORD = "/home/stevef/dev/littlebit.axcl/results/cpu7b_coord_pipelined_20261212_0928"
REFERENCE = Path("results/phase8_cpu7b_long_coding_greedy_20261211_1527.txt")


def cases():
    prompts, references = {}, {}
    for line in REFERENCE.read_text().splitlines():
        if line.startswith(("PROMPT ", "REFERENCE ")):
            kind, index, payload = line.split(" ", 2)
            (prompts if kind == "PROMPT" else references)[int(index)] = json.loads(payload)["tokens"]
    if set(prompts) != {0, 1} or set(references) != set(prompts):
        raise RuntimeError("expected two recorded prompts and references")
    if any(len(tokens) != 48 for tokens in references.values()):
        raise RuntimeError("expected 48-token references")
    return [(prompts[i], references[i]) for i in sorted(prompts)]


def run_mode(probe, chunk, samples):
    processes = []
    try:
        stages = [
            ("rpi58", common.PROTO_TAIL_WORKER, common.TAIL, "14:28", "--head",
             "192.168.1.74:17971", "192.168.10.3:17972", ""),
            ("rpi5d", common.PROTO_WORKER, common.MODEL, "0:14", "--embed",
             "192.168.1.70:17970", "", "192.168.10.3:17972"),
        ]
        for host, worker, model, layers, ownership, control, data, downstream in stages:
            command = (f"env OMP_NUM_THREADS=4 {worker} --model-dir {model} "
                       f"--model-config qwen2_5_coder_7b --layers {layers} {ownership} "
                       f"--listen {control} --threads 4 --max-pos 512 --name {host}")
            if data:
                command += f" --data-listen {data}"
            if downstream:
                command += f" --next {downstream}"
            proc = probe.run_ssh(host, "echo $$; exec timeout --signal=TERM --kill-after=5 600 " + command)
            pid = int(probe.line(proc))
            processes.append((host, pid, worker, proc))
            probe.owned_processes.append((host, pid, worker))
            probe.active_processes.append((host, proc))

        command = (
            f"env OMP_NUM_THREADS=2 {COORD} --serve --workers "
            "192.168.1.70:17970,192.168.1.74:17971 --max-pos 512 "
            f"--draft-model-dir {common.DRAFT} --draft-threads 2 --prefill-chunk {chunk}"
        )
        coord = probe.run_ssh(
            "rpi8c", "echo $$; exec timeout --signal=TERM --kill-after=5 600 " + command)
        pid = int(probe.line(coord))
        processes.append(("rpi8c", pid, COORD, coord))
        probe.owned_processes.append(("rpi8c", pid, COORD))
        probe.active_processes.append(("coordinator", coord))
        ready = json.loads(probe.until(coord, "READY ")[6:])
        if ready["mode"] != "speculative" or ready["max_context"] != 512:
            raise RuntimeError(f"unexpected coordinator: {ready}")
        common.emit("MODE", chunk, json.dumps(ready))
        for index, (prompt, expected) in enumerate(samples):
            output, stats = probe.generate(coord, prompt, len(expected))
            common.emit("CASE", chunk, index, json.dumps({"tokens": output, "stats": stats}))
            if output != expected or stats["completion_tokens"] != len(expected):
                raise RuntimeError(f"reference token mismatch for chunk={chunk}, case={index}")
        probe.active_processes.clear()
        probe.send(coord, "QUIT")
        if probe.line(coord) != "BYE" or coord.wait(timeout=30):
            raise RuntimeError("coordinator failed to shut down")
        for host, pid, _, proc in processes[:-1]:
            rc = proc.wait(timeout=30)
            common.emit("WORKER_EXIT", host, pid, rc)
            if rc:
                raise RuntimeError(f"{host} worker exit {rc}")
        common.emit("MODE_PASS", chunk)
    finally:
        probe.active_processes.clear()
        errors = []
        for host, pid, marker, proc in processes:
            if proc.poll() is None:
                try:
                    signal_owned(host, pid, marker)
                except (RuntimeError, subprocess.SubprocessError) as exc:
                    errors.append(str(exc))
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=10)
                errors.append(f"{host} SSH did not exit after cleanup")
        probe.owned_processes.clear()
        if errors:
            raise RuntimeError("; ".join(errors))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=int, nargs="+", default=[0, 32])
    args = parser.parse_args()
    if any(chunk < 0 for chunk in args.chunks):
        parser.error("chunk sizes must be nonnegative")
    samples = cases()
    check_idle()
    probe = SafetyProbe()
    probe.check_health()
    monitor = threading.Thread(target=probe.monitor, daemon=True)
    monitor.start()
    try:
        for chunk in args.chunks:
            if probe.abort.is_set():
                raise RuntimeError(f"health monitor: {probe.failure}")
            run_mode(probe, chunk, samples)
        common.emit("PASS", "chunks", args.chunks, "two 48-token references")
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
