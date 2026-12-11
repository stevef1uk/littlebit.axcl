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
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--max-pos", type=int, default=256)
    args = ap.parse_args()

    ports = free_ports(6)
    control = ports[0:3]
    data = ports[3:6]

    base = ["--model-dir", args.model_dir, "--threads", str(args.threads),
            "--max-pos", str(args.max_pos)]

    procs = []
    try:
        procs.append(Line(
            [args.worker] + base +
            ["--layers", "16:24", "--head", "--name", "w2",
             "--listen", f"127.0.0.1:{control[2]}",
             "--data-listen", f"127.0.0.1:{data[2]}"], "w2"))
        procs.append(Line(
            [args.worker] + base +
            ["--layers", "8:16", "--name", "w1",
             "--listen", f"127.0.0.1:{control[1]}",
             "--data-listen", f"127.0.0.1:{data[1]}",
             "--next", f"127.0.0.1:{data[2]}"], "w1"))
        procs.append(Line(
            [args.worker] + base +
            ["--layers", "0:8", "--embed", "--name", "w0",
             "--listen", f"127.0.0.1:{control[0]}",
             "--next", f"127.0.0.1:{data[1]}"], "w0"))

        cluster = Line(
            [args.coordinator, "--serve",
             "--workers", ",".join(f"127.0.0.1:{p}" for p in control)], "coordinator")
        procs.append(cluster)

        single = Line(
            [args.cpu, "--serve"] + base, "single")

        c_ready = json.loads(cluster.until("READY ")[6:])
        s_ready = json.loads(single.until("READY ")[6:])
        if c_ready["backend"] != "distributed":
            fail(f"coordinator backend {c_ready['backend']}")
        if c_ready["max_context"] != args.max_pos:
            fail(f"max_context {c_ready['max_context']} != {args.max_pos}")
        for key in ("vocab", "layers"):
            if c_ready[key] != s_ready[key]:
                fail(f"cluster {key} {c_ready[key]} != single {s_ready[key]}")

        prompts = [
            ([1, 2, 3, 4, 5, 6, 7, 8], 5),
            ([10, 11, 12], 3),
            ([9707, 1879, 374, 264, 10950, 17847, 13], 8),
        ]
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
