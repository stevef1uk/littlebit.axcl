#!/usr/bin/env python3
"""Experimental HTTP service over two independent distributed CPU replicas."""

import argparse
import os
from pathlib import Path

from cpu_server import WorkerClient, serve
from replica_pool import ReplicaPool


def main():
    root = Path.home() / "dev/littlebit.axcl"
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--model-name", default="qwen2.5-coder-7b-replicas")
    parser.add_argument("--replica", action="append", required=True,
                        help="ordered comma-separated worker endpoints; specify twice")
    parser.add_argument("--coordinator", required=True)
    parser.add_argument("--draft-model-dir", required=True)
    parser.add_argument("--draft-threads", type=int, default=2)
    parser.add_argument("--prefill-chunk", type=int, default=16,
                        help="target prefill chunk size (default 16; 0 disables pipelining)")
    parser.add_argument("--max-pos", type=int, default=512)
    parser.add_argument("--max-pending", type=int, default=32)
    parser.add_argument(
        "--tokenizer",
        default=str(root / "models/qwen_coder_05b_s4_ctx1024_download_20261211/tokenizer/tokenizer.json"),
    )
    args = parser.parse_args()
    if (len(args.replica) != 2 or args.draft_threads < 1 or args.max_pos < 2
            or args.prefill_chunk < 0):
        parser.error("two replicas, positive draft threads, max-pos >= 2 and nonnegative prefill chunk are required")
    if args.max_pending < 2:
        parser.error("max-pending must be at least 2")

    workers = []
    try:
        for endpoints in args.replica:
            command = [args.coordinator, "--serve", "--workers", endpoints,
                       "--max-pos", str(args.max_pos), "--draft-model-dir",
                       args.draft_model_dir, "--draft-threads", str(args.draft_threads)]
            if args.prefill_chunk:
                command += ["--prefill-chunk", str(args.prefill_chunk)]
            worker = WorkerClient(
                None, None, args.tokenizer, None, None,
                command=command,
            )
            workers.append(worker)
            if worker.meta.get("mode") != "speculative":
                raise RuntimeError(f"unexpected coordinator metadata: {worker.meta}")
        pool = ReplicaPool(workers, max_pending=args.max_pending)
    except BaseException:
        for worker in workers:
            worker.shutdown()
        raise
    serve(pool, args.host, args.port, os.environ.get("LITTLEBIT_API_KEY", ""),
          args.model_name)


if __name__ == "__main__":
    main()
