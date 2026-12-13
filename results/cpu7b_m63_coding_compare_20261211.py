#!/usr/bin/env python3
"""Compare existing M63 NPU speculative worker with recorded CPU prompts."""

import json
import re
import subprocess
import threading
import time
from pathlib import Path

import cpu7b_batch_compare_20261211 as common


def check_cmm_idle():
    result = subprocess.run(
        common.SSH + [common.HOSTS["rpi8c"], "/usr/bin/axcl/axcl-smi"],
        text=True, capture_output=True, timeout=20, check=True,
    )
    match = re.search(r"(\d+)\s+MiB\s*/\s*7040\s+MiB", result.stdout)
    if not match or int(match.group(1)) != 18:
        raise RuntimeError(f"NPU not at expected idle CMM: {result.stdout}")
    common.emit("CMM_IDLE_MIB", int(match.group(1)))
    if result.stderr:
        common.emit("AXCL_SMI_WARNING", result.stderr.strip())


def prompts():
    path = Path("results/phase8_cpu7b_long_coding_greedy_20261211_1527.txt")
    cases = {}
    for line in path.read_text().splitlines():
        if line.startswith("PROMPT "):
            _, index, value = line.split(" ", 2)
            cases[int(index)] = json.loads(value)["tokens"]
    if set(cases) != {0, 1}:
        raise RuntimeError("recorded prompts missing")
    return [cases[i] for i in sorted(cases)]


def main():
    cases = prompts()
    check_cmm_idle()
    probe = common.Probe()
    probe.check_health()
    monitor = threading.Thread(target=probe.monitor, daemon=True)
    monitor.start()
    worker = None
    pid = None
    clean_exit = False
    try:
        common.emit("CONFIG", "m63", "generation_limit", 48, "cases", len(cases))
        worker = probe.run_ssh(
            "rpi8c", "cd /home/stevef/dev/littlebit.axcl && echo $$; "
            "exec timeout --signal=INT --kill-after=20 300 env OMP_NUM_THREADS=4 "
            "./benchmarks/m63/m63_worker --npu-dir models/m63_7b_28l_m6_ctx8192",
        )
        pid = int(probe.line(worker))
        ready = json.loads(probe.until(worker, "READY ")[6:])
        if ready["cmm_idle"] != 18 or ready["cmm_aliased"] > 7040:
            raise RuntimeError(f"unexpected NPU memory status: {ready}")
        for index, prompt in enumerate(cases):
            start = time.monotonic()
            tokens, stats = probe.generate(worker, prompt, 48)
            wall_ms = (time.monotonic() - start) * 1000
            if stats["completion_tokens"] != len(tokens) or len(tokens) > 48:
                raise RuntimeError("NPU completion-token count mismatch")
            common.emit("NPU", index, json.dumps({"tokens": tokens, "stats": stats,
                                                  "request_wall_ms": wall_ms}))
        probe.send(worker, "QUIT")
        if probe.line(worker) != "BYE" or worker.wait(timeout=30) != 0:
            raise RuntimeError("NPU worker did not exit cleanly")
        clean_exit = True
        common.emit("PASS", "m63", "cases", len(cases))
    finally:
        if pid is not None and not clean_exit:
            result = subprocess.run(
                common.SSH + [common.HOSTS["rpi8c"],
                              f"if test -r /proc/{pid}/cmdline && "
                              f"grep -zFq './benchmarks/m63/m63_worker' /proc/{pid}/cmdline; "
                              f"then kill -INT {pid}; fi"],
                text=True, capture_output=True, timeout=20,
            )
            common.emit("CLEANUP_PID", pid, "rc", result.returncode, result.stderr.strip())
            if result.returncode:
                raise RuntimeError("failed to signal NPU worker")
        probe.cleanup()
        monitor.join(timeout=30)
        probe.check_health()
        check_cmm_idle()


if __name__ == "__main__":
    main()
