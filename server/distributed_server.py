#!/usr/bin/env python3
"""OpenAI-compatible API for the experimental distributed 7B coordinator."""

import argparse
import os
from pathlib import Path
import sys

from cpu_server import WorkerClient, serve


def main():
    root = Path.home() / "dev/littlebit.axcl"
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--model-name", default="qwen2.5-coder-7b-distributed")
    parser.add_argument(
        "--tokenizer",
        default=str(root / "models/qwen_coder_05b_s4_ctx1024_download_20261211/tokenizer/tokenizer.json"),
    )
    parser.add_argument(
        "--coordinator-script",
        default=str(root / "results/cpu7b_native_draft_compare_worker_20261211.py"),
    )
    args = parser.parse_args()

    worker = WorkerClient(
        None, None, args.tokenizer, None, None,
        command=[sys.executable, "-u", args.coordinator_script],
        generation_mode="npu",
    )
    if worker.meta.get("mode") != "matched_drafts" or worker.meta.get("max_context") != 512:
        worker.shutdown()
        raise RuntimeError(f"unexpected coordinator metadata: {worker.meta}")
    serve(worker, args.host, args.port, os.environ.get("LITTLEBIT_API_KEY", ""),
          args.model_name)


if __name__ == "__main__":
    main()
