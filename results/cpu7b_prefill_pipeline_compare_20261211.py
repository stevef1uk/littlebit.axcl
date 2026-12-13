#!/usr/bin/env python3
"""Compare existing target workers with isolated chunked prefill coordinator."""

import argparse
import json
import threading
from pathlib import Path

import cpu7b_batch_compare_20261211 as common


def recorded_cases():
    path = Path("results/phase8_cpu7b_long_coding_greedy_20261211_1527.txt")
    prompts, references = {}, {}
    for line in path.read_text().splitlines():
        if line.startswith(("PROMPT ", "REFERENCE ")):
            kind, index, payload = line.split(" ", 2)
            data = json.loads(payload)
            (prompts if kind == "PROMPT" else references)[int(index)] = data["tokens"]
    if set(prompts) != {0, 1} or set(references) != set(prompts):
        raise RuntimeError("recorded reference prompts or outputs missing")
    return [(prompts[i], references[i][:8]) for i in sorted(prompts)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk", type=int, required=True)
    args = parser.parse_args()
    if args.chunk < 0 or args.chunk % 4:
        parser.error("chunk must be zero or a multiple of four")
    cases = recorded_cases()
    common.emit("CONFIG", "chunk", args.chunk, "max_pos", 512,
                "target_threads", 4, "generation_limit", 8)
    probe = common.Probe()
    probe.check_health()
    monitor = threading.Thread(target=probe.monitor, daemon=True)
    monitor.start()
    try:
        probe.worker(
            "rpi58", f"env OMP_NUM_THREADS=4 {common.PROTO_TAIL_WORKER} "
            f"--model-dir {common.TAIL} --model-config qwen2_5_coder_7b "
            "--layers 14:28 --head --listen 192.168.1.74:17971 "
            "--data-listen 192.168.10.3:17972 --threads 4 --max-pos 512 --name rpi58",
        )
        probe.worker(
            "rpi5d", f"env OMP_NUM_THREADS=4 {common.PROTO_WORKER} "
            f"--model-dir {common.MODEL} --model-config qwen2_5_coder_7b "
            "--layers 0:14 --embed --listen 192.168.1.70:17970 "
            "--next 192.168.10.3:17972 --threads 4 --max-pos 512 --name rpi5d",
        )
        cluster = probe.run_ssh(
            "rpi8c", "exec timeout 300 python3 -u "
            "/tmp/cpu7b_prefill_pipeline_proto_20261211_1544.py "
            "--serve --workers 192.168.1.70:17970,192.168.1.74:17971 "
            f"--max-pos 512 --prefill-chunk {args.chunk}",
        )
        ready = json.loads(probe.until(cluster, "READY ")[6:])
        if ready["mode"] != "greedy" or ready["max_context"] != 512:
            raise RuntimeError(f"unexpected coordinator config: {ready}")
        for index, (prompt, expected) in enumerate(cases):
            tokens, stats = probe.generate(cluster, prompt, 8)
            common.emit("CLUSTER", index, json.dumps({"tokens": tokens, "stats": stats}))
            if tokens != expected or stats["completion_tokens"] != len(tokens):
                raise RuntimeError(f"reference mismatch for prompt {index}")
        probe.send(cluster, "QUIT")
        if probe.line(cluster) != "BYE" or cluster.wait(timeout=20) != 0:
            raise RuntimeError("coordinator did not exit cleanly")
        for host, pid, worker in probe.workers:
            rc = worker.wait(timeout=30)
            common.emit("WORKER_EXIT", host, pid, rc)
            if rc:
                raise RuntimeError(f"{host} worker exit {rc}")
        common.emit("PASS", "chunk", args.chunk, "cases", len(cases))
    finally:
        probe.cleanup()
        monitor.join(timeout=30)
        probe.check_health()


if __name__ == "__main__":
    main()
