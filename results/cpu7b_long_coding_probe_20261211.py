#!/usr/bin/env python3
"""Compare longer coding prompts on the existing CPU 7B prototype."""

import argparse
import json
import threading

from tokenizers import Tokenizer

import cpu7b_batch_compare_20261211 as common


PROMPTS = [
    """Complete this Python function. Return only code and do not mutate the input.

def merge_intervals(intervals):
    \"\"\"Merge overlapping or touching integer intervals.

    The input may be empty, unsorted, contain duplicates, or contain nested
    ranges. Return a new list of (start, end) tuples sorted by start.
    For example, [(5, 7), (1, 3), (2, 6), (9, 10)] becomes
    [(1, 7), (9, 10)], and [(1, 2), (2, 4)] becomes [(1, 4)].
    \"\"\"
""",
    """Implement a Python function that parses an application log and summarizes errors.
Each log entry is a dictionary with keys 'timestamp', 'level', and 'service'.
The entries may be unordered. Return a dictionary mapping each service to the
number of entries whose level is 'ERROR', ignoring entries without a service.
Also return the timestamp of the most recent error for each service. Timestamps
are ISO 8601 strings in the same timezone, so they can be compared as strings.
The input must not be modified, and empty input should produce an empty mapping.
Use only the Python standard library. Include type annotations and handle missing
or None values safely. Return only the implementation, without an explanation.
""",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["greedy", "speculative"], required=True)
    samples = parser.add_mutually_exclusive_group()
    samples.add_argument("--sample-attention", action="store_true")
    samples.add_argument("--sample-prefill", action="store_true")
    args = parser.parse_args()
    if (args.sample_attention or args.sample_prefill) and args.mode != "speculative":
        parser.error("debugger sampling requires speculative mode")
    tokenizer = Tokenizer.from_file("models/7b_original/tokenizer.json")
    cases = []
    sampling = args.sample_attention or args.sample_prefill
    prompts = PROMPTS[:1] if sampling else PROMPTS
    generation_limit = 16 if sampling else 48
    for text in prompts:
        formatted = ("<|im_start|>system\nYou are a helpful programming assistant."
                     "<|im_end|>\n<|im_start|>user\n" + text
                     + "<|im_end|>\n<|im_start|>assistant\n")
        cases.append(tokenizer.encode(formatted, add_special_tokens=False).ids)

    probe = common.Probe()
    probe.check_health()
    monitor = threading.Thread(target=probe.monitor, daemon=True)
    monitor.start()
    try:
        common.emit("CONFIG", args.mode, "target_threads", 4, "draft_threads", 2,
                    "max_pos", 512, "generation_limit", generation_limit,
                    "sample_attention", args.sample_attention,
                    "sample_prefill", args.sample_prefill)
        ref = probe.run_ssh(
            "rpi5d",
            f"exec timeout 900 env OMP_NUM_THREADS=4 {common.ROOT}/littlebit-cpu "
            f"--serve --model-dir {common.MODEL} --model-config qwen2_5_coder_7b "
            "--threads 4 --max-pos 512",
        )
        probe.until(ref, "READY ")
        references = []
        for index, prompt in enumerate(cases):
            common.emit("PROMPT", index, json.dumps({"text": prompts[index],
                                                       "tokens": prompt}))
            tokens, stats = probe.generate(ref, prompt, generation_limit)
            references.append(tokens)
            common.emit("REFERENCE", index, json.dumps({"tokens": tokens, "stats": stats}))
        probe.send(ref, "QUIT")
        if probe.line(ref) != "BYE" or ref.wait(timeout=20) != 0:
            raise RuntimeError("reference did not exit cleanly")

        tail_prefix = "env OMP_NUM_THREADS=4 "
        first_prefix = "env OMP_NUM_THREADS=4 "
        if args.sample_attention:
            tail_prefix += (
                "LITTLEBIT_GDB_TIMING=/tmp/cpu7b_long_attention_20261211_1537.log "
                f"LITTLEBIT_GDB_MIN_POS={len(cases[0])} "
                "gdb -q -batch -nx -ex 'set pagination off' "
                "-ex 'set print thread-events off' "
                "-ex 'set disable-randomization off' "
                "-ex 'source /tmp/cpu7b_gdb_long_attention_20261211_1537.py' "
                "-ex run --args "
            )
        elif args.sample_prefill:
            gdb = (
                "LITTLEBIT_GDB_TIMING=/tmp/cpu7b_long_prefill_20261211_1540.log "
                "gdb -q -batch -nx -ex 'set pagination off' "
                "-ex 'set print thread-events off' "
                "-ex 'set disable-randomization off' "
                "-ex 'source /tmp/cpu7b_gdb_prefill_20261211_1540.py' "
                "-ex run --args "
            )
            tail_prefix += gdb
            first_prefix += gdb
        probe.worker(
            "rpi58", f"{tail_prefix}{common.PROTO_TAIL_WORKER} "
            f"--model-dir {common.TAIL} --model-config qwen2_5_coder_7b "
            "--layers 14:28 --head --listen 192.168.1.74:17971 "
            "--data-listen 192.168.10.3:17972 --threads 4 --max-pos 512 --name rpi58",
        )
        probe.worker(
            "rpi5d", f"{first_prefix}{common.PROTO_WORKER} "
            f"--model-dir {common.MODEL} --model-config qwen2_5_coder_7b "
            "--layers 0:14 --embed --listen 192.168.1.70:17970 "
            "--next 192.168.10.3:17972 --threads 4 --max-pos 512 --name rpi5d",
        )
        command = (f"exec timeout 300 env OMP_NUM_THREADS=2 {common.COORD} --serve "
                   "--workers 192.168.1.70:17970,192.168.1.74:17971 --max-pos 512")
        if args.mode == "speculative":
            command += f" --draft-model-dir {common.DRAFT} --draft-threads 2"
        cluster = probe.run_ssh("rpi8c", command)
        ready = json.loads(probe.until(cluster, "READY ")[6:])
        if ready["mode"] != args.mode:
            raise RuntimeError(f"unexpected coordinator mode: {ready}")
        for index, (prompt, expected) in enumerate(zip(cases, references)):
            tokens, stats = probe.generate(cluster, prompt, generation_limit)
            common.emit("CLUSTER", index, json.dumps({"tokens": tokens, "stats": stats,
                                                      "text": tokenizer.decode(tokens)}))
            if tokens != expected or stats["completion_tokens"] != len(tokens):
                raise RuntimeError(f"reference mismatch for prompt {index}")
        probe.send(cluster, "QUIT")
        if probe.line(cluster) != "BYE" or cluster.wait(timeout=20) != 0:
            raise RuntimeError("coordinator did not exit cleanly")
        for host, pid, worker in probe.workers:
            rc = worker.wait(timeout=30)
            common.emit("WORKER_EXIT", host, pid, rc)
            if rc != 0:
                raise RuntimeError(f"{host} worker exit {rc}")
        common.emit("PASS", args.mode, "cases", len(cases))
    finally:
        probe.cleanup()
        monitor.join(timeout=30)
        probe.check_health()


if __name__ == "__main__":
    main()
