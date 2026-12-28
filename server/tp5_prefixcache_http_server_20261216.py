#!/usr/bin/env python3
"""OpenAI-compatible persistent streaming HTTP server for 5-Pi uneven TP-5
(`tp-daemon-prefixcache-tp5`) with opt-in KV prefix caching and SSH JumpHost
support.

Leaves tp_prefixcache_http_server_20261214.py and all TP-4 scripts untouched.
"""

import argparse
from http.server import ThreadingHTTPServer
import pathlib
import shlex
import signal
import sys
import threading

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from multiseq_http_server_20261213 import NodeHealthMonitor  # noqa: E402
from tp_prefixcache_http_server_20261214 import (  # noqa: E402
    PrefixCacheTpBridge,
    make_prefixcache_handler,
)


def build_ssh_rank_cmd_tp5(
    ssh_target: str,
    bin_path: str,
    rank: int,
    world: int,
    peers_csv: str,
    base_port: int,
    shard_dir: str,
    model_config: str,
    max_pos: int,
    max_slots: int,
    prefill_chunk: int,
    max_batch_tokens: int,
    max_queue: int,
    threads: int,
    jump_host: str = "",
):
    remote = (
        f"OMP_NUM_THREADS={threads} {bin_path} "
        f"--rank {rank} --world {world} --peers {shlex.quote(peers_csv)} "
        f"--base-port {base_port} --shard-dir {shlex.quote(shard_dir)} "
        f"--model-config {shlex.quote(model_config)} --max-pos {max_pos} "
        f"--max-slots {max_slots} --prefill-chunk {prefill_chunk} "
        f"--max-batch-tokens {max_batch_tokens} --max-queue {max_queue} "
        f"--threads {threads}"
    )
    if ssh_target == "local":
        return ["bash", "-c", remote]
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]
    if jump_host and ssh_target != jump_host:
        cmd += ["-J", jump_host]
    cmd += [ssh_target, remote]
    return cmd


def main():
    ap = argparse.ArgumentParser(
        description="5-Pi TP-5 prefix-cache HTTP server (with JumpHost support)"
    )
    ap.add_argument("--rank-spec", action="append", required=True)
    ap.add_argument("--jump-host", default="", help="Optional SSH JumpHost (e.g. stevef@192.168.1.60)")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--model-config", default="qwen2_5_coder_14b")
    ap.add_argument("--model-id", default="qwen2.5-coder-14b-int4-tp5")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18891)
    ap.add_argument("--base-port", type=int, default=22100)
    ap.add_argument("--max-pos", type=int, default=1024)
    ap.add_argument("--max-slots", type=int, default=4)
    ap.add_argument("--prefill-chunk", type=int, default=8)
    ap.add_argument("--max-batch-tokens", type=int, default=8)
    ap.add_argument("--max-queue", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--node-health", action="append", default=[])
    args = ap.parse_args()

    specs = [s.split("|", 3) for s in args.rank_spec]
    world = len(specs)
    if world not in (1, 2, 4, 5):
        raise SystemExit("world size (--rank-spec count) must be 1, 2, 4, or 5")
    peers_csv = ",".join(s[1] for s in specs)
    cmds = [
        build_ssh_rank_cmd_tp5(
            s[0], s[2], r, world, peers_csv, args.base_port, s[3],
            args.model_config, args.max_pos, args.max_slots,
            args.prefill_chunk, args.max_batch_tokens, args.max_queue,
            args.threads, jump_host=args.jump_host,
        )
        for r, s in enumerate(specs)
    ]
    node_hosts = [tuple(spec.split("=", 1)) for spec in args.node_health if "=" in spec]

    bridge = PrefixCacheTpBridge(cmds[0], cmds[1:], args.tokenizer, model_id=args.model_id)
    monitor = NodeHealthMonitor(node_hosts)
    monitor.start()

    class LargeBacklogHTTPServer(ThreadingHTTPServer):
        request_queue_size = 128
        allow_reuse_address = True

    server = LargeBacklogHTTPServer(
        (args.host, args.port), make_prefixcache_handler(bridge, monitor)
    )
    server.daemon_threads = True

    def handle_sig(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    sys.stderr.write(
        f"[tp5-prefixcache-http] listening on http://{args.host}:{args.port} "
        f"model={args.model_id} world={world} slots={args.max_slots} chunk={args.prefill_chunk}\n"
    )
    sys.stderr.flush()

    try:
        server.serve_forever()
    finally:
        server.server_close()
        monitor.stop()
        bridge.shutdown()
        sys.stderr.write("[tp5-prefixcache-http] stopped cleanly\n")
        sys.stderr.flush()


if __name__ == "__main__":
    main()
