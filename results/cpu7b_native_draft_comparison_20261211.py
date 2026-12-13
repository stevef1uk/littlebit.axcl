#!/usr/bin/env python3
"""Run matched CPU/NPU draft requests on the same distributed target."""

import json
import subprocess
import threading

import cpu7b_batch_compare_20261211 as common
from cpu7b_npu_draft_compare_20261211 import cases, check_idle


def request(probe, worker, mode, prompt, expected):
    probe.send(worker, f"GEN {mode} 48 " + " ".join(map(str, prompt)))
    output = []
    while True:
        line = probe.line(worker)
        if line.startswith("CHUNK "):
            output.extend(int(token) for token in line.split()[1:])
        elif line.startswith("DONE "):
            stats = json.loads(line[5:])
            if output != expected or stats["completion_tokens"] != len(output):
                raise RuntimeError(f"{mode} output differs from CPU target reference")
            return output, stats
        elif line.startswith("ERROR"):
            raise RuntimeError(line)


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
        worker = probe.run_ssh(
            "rpi8c", "cd /home/stevef/dev/littlebit.axcl && echo $$; "
            "exec timeout --signal=INT --kill-after=45 300 env PYTHONPATH=. "
            "/usr/bin/python3 -u results/cpu7b_native_draft_compare_worker_20261211.py",
        )
        pid = int(probe.line(worker))
        ready = json.loads(probe.until(worker, "READY ")[6:])
        if ready["mode"] != "matched_drafts" or ready["max_context"] != 512:
            raise RuntimeError(f"unexpected coordinator: {ready}")
        for index, (prompt, reference) in enumerate(samples):
            for mode in (("cpu", "npu") if index == 0 else ("npu", "cpu")):
                output, stats = request(probe, worker, mode, prompt, reference)
                common.emit("MATCHED", index, mode,
                            json.dumps({"tokens": output, "stats": stats}))
        probe.send(worker, "QUIT")
        if probe.line(worker) != "BYE" or worker.wait(timeout=60) != 0:
            raise RuntimeError("coordinator did not exit cleanly")
        clean_exit = True
        for host, _, target in probe.workers:
            if target.wait(timeout=30):
                raise RuntimeError(f"{host} target worker did not exit cleanly")
        common.emit("PASS", "four paired CPU-target reference comparisons")
    finally:
        try:
            if pid is not None and not clean_exit:
                result = subprocess.run(
                    common.SSH + [common.HOSTS["rpi8c"],
                                  f"if test -r /proc/{pid}/cmdline && "
                                  f"grep -zFq 'cpu7b_native_draft_compare_worker_20261211.py' /proc/{pid}/cmdline; "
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
