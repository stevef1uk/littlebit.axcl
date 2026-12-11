#!/usr/bin/env python3
"""Exercise the littlebit-cpu line protocol (READY/GEN/CHUNK/DONE/QUIT/BYE)."""

import argparse
import json
import subprocess
import sys


def fail(msg):
    sys.stderr.write("FAIL: " + msg + "\n")
    sys.exit(1)


class Worker:
    def __init__(self, argv):
        self.proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )

    def send(self, line):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def readline(self):
        line = self.proc.stdout.readline()
        if not line:
            rc = self.proc.wait()
            fail(f"worker closed unexpectedly (rc={rc})")
        return line.strip()

    def until(self, prefix):
        while True:
            line = self.readline()
            if line.startswith(prefix):
                return line
            if line.startswith("ERROR"):
                fail("worker error: " + line)


def gen(worker, max_tokens, ids):
    worker.send(f"GEN {max_tokens} " + " ".join(str(t) for t in ids))
    chunks = []
    while True:
        line = worker.readline()
        if line.startswith("CHUNK"):
            chunks.extend(int(x) for x in line.split()[1:])
        elif line.startswith("DONE "):
            return chunks, json.loads(line[5:])
        elif line.startswith("ERROR"):
            fail("worker error: " + line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--max-pos", type=int, default=256)
    args = ap.parse_args()

    w = Worker([args.worker, "--model-dir", args.model_dir, "--serve",
                "--threads", str(args.threads), "--max-pos", str(args.max_pos)])

    ready = json.loads(w.until("READY ")[6:])
    for key in ("backend", "kernel", "max_context", "vocab", "layers"):
        if key not in ready:
            fail(f"READY missing {key}: {ready}")
    if ready["max_context"] != args.max_pos:
        fail(f"max_context {ready['max_context']} != {args.max_pos}")

    prompt = [1, 2, 3, 4, 5, 6, 7, 8]
    chunks, stats = gen(w, 5, prompt)
    if stats["prompt_tokens"] != len(prompt):
        fail(f"prompt_tokens {stats['prompt_tokens']} != {len(prompt)}")
    if stats["completion_tokens"] != len(chunks):
        fail(f"completion_tokens {stats['completion_tokens']} != chunks {len(chunks)}")
    if not chunks:
        fail("no tokens generated")
    for key in ("prompt_eval_ms", "prompt_tok_s", "decode_ms", "decode_tok_s"):
        if key not in stats:
            fail(f"DONE missing {key}")

    chunks2, stats2 = gen(w, 3, [10, 11, 12])
    if stats2["prompt_tokens"] != 3:
        fail("KV cache not reset between requests")
    if not chunks2:
        fail("second request generated no tokens")

    w.send("GEN 0 1 2 3")
    if not w.readline().startswith("ERROR"):
        fail("invalid max_tokens accepted")

    w.send(f"GEN 2 {ready['vocab']}")
    if not w.readline().startswith("ERROR"):
        fail("out-of-range token accepted")

    w.send("QUIT")
    if w.readline() != "BYE":
        fail("missing BYE after QUIT")
    rc = w.proc.wait(timeout=30)
    if rc != 0:
        fail(f"worker exit code {rc}")

    print(f"line protocol OK kernel={ready['kernel']} backend={ready['backend']}")


if __name__ == "__main__":
    main()
