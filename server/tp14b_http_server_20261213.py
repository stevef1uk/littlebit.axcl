#!/usr/bin/env python3
"""Independent OpenAI-compatible persistent streaming HTTP server for full-model
14B (or 7B) 4-way Tensor Parallelism (`tp-daemon`).

Separate implementation: does not modify multiseq_http_server_20261213.py or
any existing 7B pipeline service. Reuses the verified HTTP/SSE handler logic
and supervises all 4 TP ranks (clean shutdown + failure detection if any rank
exits).
"""

import argparse
from http.server import ThreadingHTTPServer
import json
import os
import pathlib
import shlex
import signal
import subprocess
import sys
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from multiseq_http_server_20261213 import (  # noqa: E402
    DEFAULT_EOS_TOKENS,
    NodeHealthMonitor,
    SchedulerBridge,
    make_handler,
)


class TpDaemonBridge(SchedulerBridge):
    """Supervises tp-daemon rank 0 (JSON-lines stdin/stdout) plus optional
    follower rank subprocesses (ranks 1..W-1). If any rank exits unexpectedly,
    the service immediately transitions to unhealthy (503) and wakes pending
    requests."""

    def __init__(self, rank0_cmd, follower_cmds, tokenizer_path, *,
                 model_id="qwen2.5-coder-14b-int4-tp4",
                 eos_tokens=DEFAULT_EOS_TOKENS):
        self.follower_procs = []
        for idx, fcmd in enumerate(follower_cmds, start=1):
            p = subprocess.Popen(
                fcmd,
                stdout=subprocess.DEVNULL,
                stderr=sys.stderr,
                text=True,
            )
            self.follower_procs.append((idx, p))

        # Brief pause so follower listeners bind before rank 0 connects.
        if self.follower_procs:
            time.sleep(0.6)

        try:
            # Initialize base SchedulerBridge with our custom rank0_cmd.
            from collections import deque
            from tokenizers import Tokenizer

            self.tokenizer = Tokenizer.from_file(tokenizer_path)
            self.model_id = model_id
            self.eos_tokens = list(eos_tokens)
            self.start_time = time.monotonic()

            self._write_lock = threading.Lock()
            self._state_lock = threading.Lock()
            self._pending = {}
            self._active_ids = set()
            self._queued_ids = set()
            self._recent_records = deque(maxlen=2000)
            self._total_completed = 0
            self._total_cancelled = 0
            self._total_errors = 0
            self._total_gen_tokens = 0
            self._shutting_down = False
            self._rank_failed = False

            self.proc = subprocess.Popen(
                rank0_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=sys.stderr,
                text=True,
                bufsize=1,
            )

            ready_line = self.proc.stdout.readline()
            if not ready_line:
                raise RuntimeError("tp-daemon rank 0 exited before ready")
            self.meta = json.loads(ready_line)
            if self.meta.get("event") != "ready":
                raise RuntimeError(f"unexpected tp-daemon banner: {self.meta}")

            self._reader_thread = threading.Thread(
                target=self._reader_loop, daemon=True
            )
            self._reader_thread.start()

            self._watch_stop = threading.Event()
            self._watch_thread = threading.Thread(
                target=self._watch_followers, daemon=True
            )
            self._watch_thread.start()
        except BaseException:
            self._kill_followers()
            raise

    def is_alive(self):
        if self._shutting_down or self._rank_failed or self.proc.poll() is not None:
            return False
        for _, p in self.follower_procs:
            if p.poll() is not None:
                return False
        return True

    def _watch_followers(self):
        while not self._watch_stop.wait(1.0):
            if self._shutting_down:
                return
            for r, p in self.follower_procs:
                if p.poll() is not None:
                    self._rank_failed = True
                    sys.stderr.write(
                        f"[tp14b-http] follower rank {r} exited unexpectedly (rc={p.returncode})\n"
                    )
                    sys.stderr.flush()
                    # Terminate rank 0 so pending requests wake with 503.
                    try:
                        self.proc.terminate()
                    except Exception:
                        pass
                    return

    def _kill_followers(self):
        for _, p in self.follower_procs:
            if p.poll() is None:
                try:
                    p.terminate()
                    p.wait(timeout=5)
                except Exception:
                    p.kill()

    def shutdown(self):
        self._shutting_down = True
        self._watch_stop.set()
        try:
            self._send_cmd("SHUTDOWN")
        except Exception:
            pass
        try:
            self.proc.wait(timeout=25)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        # Rank 0 broadcasts kOpShutdown to all followers so they exit rc=0.
        for r, p in self.follower_procs:
            try:
                p.wait(timeout=20)
                if p.returncode != 0:
                    sys.stderr.write(
                        f"[tp14b-http] WARN follower rank {r} exited rc={p.returncode}\n"
                    )
            except subprocess.TimeoutExpired:
                p.terminate()
                p.wait(timeout=5)
        self._reader_thread.join(timeout=2.0)


def build_ssh_rank_cmd(ssh_target, bin_path, rank, world, peers_csv, base_port,
                       shard_dir, model_config, max_pos, max_slots,
                       prefill_chunk, max_batch_tokens, max_queue, threads):
    remote = (
        f"OMP_NUM_THREADS={threads} {bin_path} "
        f"--rank {rank} --world {world} --peers {peers_csv} "
        f"--base-port {base_port} --shard-dir {shard_dir} "
        f"--model-config {model_config} --max-pos {max_pos} "
        f"--max-slots {max_slots} --prefill-chunk {prefill_chunk} "
        f"--max-batch-tokens {max_batch_tokens} --max-queue {max_queue} "
        f"--threads {threads}"
    )
    if ssh_target == "local":
        return ["bash", "-c", remote]
    return [
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
        ssh_target, remote,
    ]


def main():
    ap = argparse.ArgumentParser(
        description="Persistent OpenAI-compatible streaming HTTP server for 14B/7B TP-4"
    )
    ap.add_argument(
        "--rank-spec",
        action="append",
        required=True,
        help="Ordered rank spec (rank 0 first): ssh_target|ip|tp_daemon_bin|shard_dir",
    )
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--model-config", default="qwen2_5_coder_14b")
    ap.add_argument("--model-id", default="qwen2.5-coder-14b-int4-tp4")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18891)
    ap.add_argument("--base-port", type=int, default=19800)
    ap.add_argument("--max-pos", type=int, default=512)
    ap.add_argument("--max-slots", type=int, default=4)
    ap.add_argument("--prefill-chunk", type=int, default=16)
    ap.add_argument("--max-batch-tokens", type=int, default=16)
    ap.add_argument("--max-queue", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--node-health", action="append", default=[])
    args = ap.parse_args()

    specs = [s.split("|") for s in args.rank_spec]
    world = len(specs)
    if world not in (1, 2, 4):
        raise SystemExit("world size (--rank-spec count) must be 1, 2, or 4")
    peers_csv = ",".join(s[1] for s in specs)

    cmds = [
        build_ssh_rank_cmd(
            s[0], s[2], r, world, peers_csv, args.base_port, s[3],
            args.model_config, args.max_pos, args.max_slots,
            args.prefill_chunk, args.max_batch_tokens, args.max_queue,
            args.threads,
        )
        for r, s in enumerate(specs)
    ]

    node_hosts = []
    for spec in args.node_health:
        if "=" in spec:
            n, t = spec.split("=", 1)
            node_hosts.append((n, t))

    bridge = TpDaemonBridge(
        cmds[0], cmds[1:], args.tokenizer, model_id=args.model_id
    )
    monitor = NodeHealthMonitor(node_hosts)
    monitor.start()

    class LargeBacklogHTTPServer(ThreadingHTTPServer):
        request_queue_size = 128
        allow_reuse_address = True

    server = LargeBacklogHTTPServer(
        (args.host, args.port), make_handler(bridge, monitor)
    )
    server.daemon_threads = True

    def handle_sig(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    sys.stderr.write(
        f"[tp14b-http] listening on http://{args.host}:{args.port} "
        f"model={args.model_id} world={world} slots={args.max_slots} "
        f"chunk={args.prefill_chunk} max_queue={args.max_queue}\n"
    )
    sys.stderr.flush()

    try:
        server.serve_forever()
    finally:
        server.server_close()
        monitor.stop()
        bridge.shutdown()
        sys.stderr.write("[tp14b-http] stopped cleanly\n")
        sys.stderr.flush()


if __name__ == "__main__":
    main()
