#!/usr/bin/env python3
"""Compare a 3-stage CPU layer pipeline against the single-node CPU backend."""

import argparse
import json
import socket
import subprocess
import sys


def fail(msg):
    sys.stderr.write("FAIL: " + msg + "\n")
    raise SystemExit(1)


def free_ports(count):
    sockets = []
    ports = []
    try:
        for _ in range(count):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", 0))
            ports.append(s.getsockname()[1])
            sockets.append(s)
    finally:
        for s in sockets:
            s.close()
    if len(set(ports)) != count:
        fail("ephemeral port collision")
    return ports


def parse_splits(text):
    ranges = []
    try:
        for item in text.split(","):
            bounds = item.split(":")
            if len(bounds) != 2:
                raise ValueError
            begin, end = (int(value) for value in bounds)
            if begin < 0 or end <= begin:
                raise ValueError
            if begin != (ranges[-1][1] if ranges else 0):
                raise ValueError
            ranges.append((begin, end))
    except ValueError as exc:
        raise ValueError("splits must be contiguous ranges starting at 0") from exc
    if not ranges:
        raise ValueError("at least one layer split is required")
    return ranges


class Line:
    def __init__(self, argv, name):
        self.name = name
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
            fail(f"{self.name} closed unexpectedly (rc={rc})")
        return line.strip()

    def until(self, prefix):
        while True:
            line = self.readline()
            if line.startswith(prefix):
                return line
            if line.startswith("ERROR"):
                fail(f"{self.name} error: {line}")

    def gen(self, max_tokens, ids):
        self.send(f"GEN {max_tokens} " + " ".join(str(t) for t in ids))
        chunks = []
        while True:
            line = self.readline()
            if line.startswith("CHUNK"):
                chunks.extend(int(x) for x in line.split()[1:])
            elif line.startswith("DONE "):
                return chunks, json.loads(line[5:])
            elif line.startswith("ERROR"):
                fail(f"{self.name} error: {line}")


def stop(line, timeout=30):
    if line.proc.poll() is None and line.proc.stdin is not None:
        try:
            line.send("QUIT")
        except (BrokenPipeError, ValueError):
            pass
    try:
        return line.proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        line.proc.kill()
        return line.proc.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", required=True)
    ap.add_argument("--coordinator", required=True)
    ap.add_argument("--cpu", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--model-config", default="qwen2_5_coder_0_5b")
    ap.add_argument("--splits", default="0:8,8:16,16:24")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--max-pos", type=int, default=256)
    ap.add_argument("--prefill-chunk", type=int, default=0)
    ap.add_argument("--draft-model-dir")
    args = ap.parse_args()

    try:
        ranges = parse_splits(args.splits)
    except ValueError as exc:
        ap.error(str(exc))

    ports = free_ports(2 * len(ranges) - 1)
    control = ports[:len(ranges)]
    data = ports[len(ranges):]

    base = ["--model-dir", args.model_dir, "--threads", str(args.threads),
            "--max-pos", str(args.max_pos), "--model-config", args.model_config]

    procs = []
    try:
        for i, (begin, end) in enumerate(ranges):
            command = [args.worker] + base + [
                "--layers", f"{begin}:{end}",
                "--name", f"w{i}",
                "--listen", f"127.0.0.1:{control[i]}",
            ]
            if i == 0:
                command.append("--embed")
            else:
                command.extend(["--data-listen", f"127.0.0.1:{data[i - 1]}"])
            if i == len(ranges) - 1:
                command.append("--head")
            else:
                command.extend(["--next", f"127.0.0.1:{data[i]}"])
            procs.append(Line(command, f"w{i}"))

        coord_cmd = [args.coordinator, "--serve",
                     "--workers", ",".join(f"127.0.0.1:{p}" for p in control),
                     "--prefill-chunk", str(args.prefill_chunk)]
        if args.draft_model_dir:
            coord_cmd += ["--draft-model-dir", args.draft_model_dir,
                          "--draft-threads", str(args.threads)]
        cluster = Line(coord_cmd, "coordinator")
        procs.append(cluster)

        single = Line(
            [args.cpu, "--serve"] + base, "single")

        c_ready = json.loads(cluster.until("READY ")[6:])
        s_ready = json.loads(single.until("READY ")[6:])
        if c_ready["backend"] != "distributed":
            fail(f"coordinator backend {c_ready['backend']}")
        if c_ready["max_context"] != args.max_pos:
            fail(f"max_context {c_ready['max_context']} != {args.max_pos}")
        if ranges[-1][1] != c_ready["layers"]:
            fail(f"last split ends at {ranges[-1][1]} != layers {c_ready['layers']}")
        for key in ("vocab", "layers"):
            if c_ready[key] != s_ready[key]:
                fail(f"cluster {key} {c_ready[key]} != single {s_ready[key]}")

        prompts = [
            ([1, 2, 3, 4, 5, 6, 7, 8], 5),
            ([10, 11, 12], 3),
            ([9707, 1879, 374, 264, 10950, 17847, 13], 8),
        ]
        if args.prefill_chunk:
            prompts.extend((list(range(1, length + 1)), 4) for length in (31, 32, 33, 65))
        for ids, gen in prompts:
            c_chunks, c_stats = cluster.gen(gen, ids)
            s_chunks, s_stats = single.gen(gen, ids)
            if c_chunks != s_chunks:
                fail(f"prompt {ids}: cluster {c_chunks} != single {s_chunks}")
            if c_stats["prompt_tokens"] != s_stats["prompt_tokens"]:
                fail(f"prompt {ids}: prompt_tokens mismatch")
            if c_stats["completion_tokens"] != len(c_chunks):
                fail(f"prompt {ids}: completion_tokens {c_stats['completion_tokens']} != {len(c_chunks)}")
            print(f"prompt {ids} -> {c_chunks}")

        cluster.send("GEN 0 1 2 3")
        if not cluster.readline().startswith("ERROR"):
            fail("invalid max_tokens accepted")
        cluster.send(f"GEN 2 {c_ready['vocab']}")
        if not cluster.readline().startswith("ERROR"):
            fail("out-of-range token accepted")

        cluster.send("QUIT")
        if cluster.readline() != "BYE":
            fail("missing BYE after QUIT")
        if cluster.proc.wait(timeout=30) != 0:
            fail("coordinator exit code")
        procs.remove(cluster)
        for proc in procs:
            if proc.proc.wait(timeout=30) != 0:
                fail(f"{proc.name} exit code")
        procs.clear()
        if stop(single) != 0:
            fail("single-node exit code")

        print("distributed line protocol OK")
    finally:
        for proc in procs:
            if proc.proc.poll() is None:
                proc.proc.terminate()
                try:
                    proc.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.proc.kill()
        if "single" in locals() and single.proc.poll() is None:
            stop(single)


if __name__ == "__main__":
    main()
