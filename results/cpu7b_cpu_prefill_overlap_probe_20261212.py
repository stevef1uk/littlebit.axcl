#!/usr/bin/env python3
"""Compare serial and overlapping CPU-draft prefill on one wired replica."""

import json
import subprocess
import threading

import cpu7b_batch_compare_20261211 as common
from cpu7b_25gbe_rebaseline_20261212 import GuardedProbe
from cpu7b_cpu_prefill_pipeline_20261212 import cases
from cpu7b_replica_sustained_20261212 import signal_owned
from cpu7b_scaling_3_4_20261211_2234 import PI5B_WORKER
from cpu7b_replica_service_benchmark_20261211_2335 import TAIL
from cpu7b_two_replica_wired_20261212 import DRAFT, MODEL, ROOT, boot_id


EXPERIMENT = f"{ROOT}/cpu7b-overlap-exp-20261212-2305"
COORDINATOR = f"{EXPERIMENT}/cpu7b_cpu_prefill_overlap_20261212.py"
DRAFT_WORKER = f"{ROOT}/bin/littlebit-worker-prefill-20261212"


def main():
    samples = cases()
    probe = GuardedProbe()
    probe.check_health()
    monitor = threading.Thread(target=probe.monitor, daemon=True)
    monitor.start()
    processes = []
    try:
        stages = [
            ("rpi5b", PI5B_WORKER, TAIL, "14:28", "--head",
             "192.168.10.2:18071", "--data-listen 192.168.10.2:18072", 4),
            ("rpi4-4", DRAFT_WORKER, MODEL, "0:14", "--embed",
             "192.168.10.4:18070", "--next 192.168.10.2:18072", 4),
            ("rpi4-4", DRAFT_WORKER, DRAFT, "0:24", "--embed --head",
             "127.0.0.1:17975", "", 2),
        ]
        for host, worker, model, layers, ownership, address, extra, threads in stages:
            config = "qwen2_5_coder_0_5b" if layers == "0:24" else "qwen2_5_coder_7b"
            command = (
                f"env OMP_NUM_THREADS={threads} {worker} --model-dir {model} "
                f"--model-config {config} --layers {layers} {ownership} "
                f"--listen {address} --threads {threads} --max-pos 512 "
                f"--name {host} {extra}"
            )
            process = probe.run_ssh(
                host, "echo $$; exec timeout --signal=TERM --kill-after=5 900 " + command)
            pid = int(probe.line(process))
            processes.append((host, pid, worker, process))
            probe.owned_processes.append((host, pid, worker))
            probe.active_processes.append((f"{host}:{address}", process))

        command = (
            f"env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 "
            f"{ROOT}/.venv-cpu-service-20261212/bin/python -u {COORDINATOR} "
            "--workers 192.168.10.4:18070,192.168.10.2:18071 "
            "--draft-endpoint 127.0.0.1:17975"
        )
        coordinator = probe.run_ssh(
            "rpi4-4", "echo $$; exec timeout --signal=TERM --kill-after=5 900 " + command)
        pid = int(probe.line(coordinator))
        processes.append(("rpi4-4", pid, COORDINATOR, coordinator))
        probe.owned_processes.append(("rpi4-4", pid, COORDINATOR))
        probe.active_processes.append(("coordinator", coordinator))
        ready = json.loads(probe.until(coordinator, "READY ")[6:])
        if ready["max_context"] != 512:
            raise RuntimeError(f"unexpected coordinator context: {ready}")

        runs = [
            ("warmup", "serial", 0, 16), ("warmup", "overlap", 1, 16),
            ("measured", "serial", 0, 48), ("measured", "overlap", 0, 48),
            ("measured", "overlap", 1, 48), ("measured", "serial", 1, 48),
            ("measured", "overlap", 0, 48), ("measured", "serial", 0, 48),
            ("measured", "serial", 1, 48), ("measured", "overlap", 1, 48),
        ]
        for phase, mode, index, count in runs:
            if probe.abort.is_set():
                raise RuntimeError(f"health monitor: {probe.failure}")
            probe.phase = f"{phase}-{mode}"
            prompt, expected = samples[index]
            probe.send(coordinator, f"GEN {mode} {count} " + " ".join(map(str, prompt)))
            output = []
            while True:
                line = probe.line(coordinator)
                if line.startswith("CHUNK "):
                    output.extend(int(token) for token in line.split()[1:])
                elif line.startswith("DONE "):
                    stats = json.loads(line[5:])
                    break
                elif line.startswith("ERROR"):
                    raise RuntimeError(line)
            if probe.abort.is_set():
                raise RuntimeError(f"health monitor: {probe.failure}")
            if output != expected[:count] or stats["completion_tokens"] != count:
                raise RuntimeError(f"token mismatch for {phase} {mode} prompt {index}")
            common.emit("CASE", json.dumps({
                "phase": phase, "mode": mode, "prompt_index": index,
                "prompt_tokens": len(prompt), "tokens": output, "stats": stats,
            }))

        probe.phase = "shutdown"
        probe.active_processes.clear()
        probe.send(coordinator, "QUIT")
        if probe.line(coordinator) != "BYE" or coordinator.wait(timeout=60):
            raise RuntimeError("coordinator did not exit cleanly")
        for host, pid, _, process in processes[:-1]:
            rc = process.wait(timeout=60)
            common.emit("WORKER_EXIT", host, pid, rc)
            if rc:
                raise RuntimeError(f"worker {host}:{pid} exited {rc}")
        common.emit("PASS", "CPU draft overlap", "two prompts", "two samples per mode")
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
