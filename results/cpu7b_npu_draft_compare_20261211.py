#!/usr/bin/env python3
"""Compare the experimental NPU draft against recorded CPU-target outputs."""

import json
import re
import subprocess
import threading
from pathlib import Path

import cpu7b_batch_compare_20261211 as common


def check_idle():
    result = subprocess.run(
        common.SSH + [common.HOSTS["rpi8c"], "/usr/bin/axcl/axcl-smi"],
        text=True, capture_output=True, timeout=20, check=True,
    )
    if result.stderr:
        raise RuntimeError(f"AXCL status error: {result.stderr.strip()}")
    match = re.search(r"(\d+)\s+MiB\s*/\s*7040\s+MiB", result.stdout)
    if (not match or int(match.group(1)) != 18
            or re.search(r"\|\s*0\s+\d+\s+\S+", result.stdout)):
        raise RuntimeError(f"AXCL is not idle: {result.stdout}")
    common.emit("CMM_IDLE_MIB", 18)


def cases():
    path = Path("results/phase8_cpu7b_long_coding_greedy_20261211_1527.txt")
    prompts, references = {}, {}
    for line in path.read_text().splitlines():
        if line.startswith(("PROMPT ", "REFERENCE ")):
            kind, index, payload = line.split(" ", 2)
            data = json.loads(payload)
            (prompts if kind == "PROMPT" else references)[int(index)] = data["tokens"]
    if set(prompts) != {0, 1} or set(references) != set(prompts):
        raise RuntimeError("recorded prompts or references missing")
    if any(len(references[i]) != 48 for i in prompts):
        raise RuntimeError("expected 48-token references")
    return [(prompts[i], references[i]) for i in sorted(prompts)]


def main():
    samples = cases()
    check_idle()
    probe = common.Probe()
    probe.check_health()
    monitor = threading.Thread(target=probe.monitor, daemon=True)
    monitor.start()
    pid = None
    clean_exit = False
    try:
        for host, command in [
            ("rpi58", f"env OMP_NUM_THREADS=4 {common.PROTO_TAIL_WORKER} "
             f"--model-dir {common.TAIL} --model-config qwen2_5_coder_7b "
             "--layers 14:28 --head --listen 192.168.1.74:17971 "
             "--data-listen 192.168.10.3:17972 --threads 4 --max-pos 512 --name rpi58"),
            ("rpi5d", f"env OMP_NUM_THREADS=4 {common.PROTO_WORKER} "
             f"--model-dir {common.MODEL} --model-config qwen2_5_coder_7b "
             "--layers 0:14 --embed --listen 192.168.1.70:17970 "
             "--next 192.168.10.3:17972 --threads 4 --max-pos 512 --name rpi5d"),
        ]:
            probe.worker(host, command)
        coordinator = probe.run_ssh(
            "rpi8c", "cd /home/stevef/dev/littlebit.axcl && echo $$; "
            "exec timeout --signal=INT --kill-after=30 300 env PYTHONPATH=. "
            "/usr/bin/python3 -u results/cpu7b_npu_draft_proto_20261211.py",
        )
        pid = int(probe.line(coordinator))
        ready = json.loads(probe.until(coordinator, "READY ")[6:])
        if ready["mode"] != "npu_draft" or ready["max_context"] != 512:
            raise RuntimeError(f"unexpected coordinator: {ready}")
        for index, (prompt, expected) in enumerate(samples):
            output, stats = probe.generate(coordinator, prompt, 48)
            common.emit("NPU_DRAFT", index, json.dumps({"tokens": output, "stats": stats}))
            if output != expected or stats["completion_tokens"] != len(output):
                raise RuntimeError(f"CPU target reference mismatch: case {index}")
        probe.send(coordinator, "QUIT")
        if probe.line(coordinator) != "BYE" or coordinator.wait(timeout=30) != 0:
            raise RuntimeError("coordinator did not exit cleanly")
        clean_exit = True
        for host, _, worker in probe.workers:
            if worker.wait(timeout=30):
                raise RuntimeError(f"{host} worker did not exit cleanly")
        common.emit("PASS", "two CPU-target references, 48 tokens each")
    finally:
        try:
            if pid is not None and not clean_exit:
                result = subprocess.run(
                    common.SSH + [common.HOSTS["rpi8c"],
                                  f"if test -r /proc/{pid}/cmdline && "
                                  f"grep -zFq 'cpu7b_npu_draft_proto_20261211.py' /proc/{pid}/cmdline; "
                                  f"then kill -INT {pid}; fi"],
                    text=True, capture_output=True, timeout=20,
                )
                common.emit("COORDINATOR_CLEANUP", pid, result.returncode, result.stderr.strip())
                if result.returncode:
                    raise RuntimeError("failed to signal coordinator")
        finally:
            probe.cleanup()
            monitor.join(timeout=30)
            if monitor.is_alive():
                raise RuntimeError("health monitor did not stop")
            probe.check_health()
            check_idle()


if __name__ == "__main__":
    main()
