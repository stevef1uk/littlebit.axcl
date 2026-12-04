#!/usr/bin/env python3
"""Optional bounded activation diagnostics; refuses to run during GPU evaluation.

This script is intentionally not run by M22A while HumanEval has exclusive
GPU access. It uses torch.load only after a resource check and processes one
split in chunks, never expanding binary factors.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--chunk", type=int, default=128)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) not in ("", "-1"):
        raise SystemExit("refusing: set CUDA_VISIBLE_DEVICES='' for diagnostics")
    mem = subprocess.check_output(["awk", "/MemAvailable/{print $2}", "/proc/meminfo"], text=True).strip()
    if int(mem) < 4 * 1024 * 1024:
        raise SystemExit("refusing: less than 4 GiB MemAvailable")
    gpu = subprocess.run(["pgrep", "-af", "humaneval|run_humaneval"], capture_output=True, text=True)
    if gpu.returncode == 0:
        raise SystemExit("refusing: HumanEval process appears active")
    try:
        import torch
    except ImportError as exc:
        raise SystemExit(f"torch unavailable: {exc}")
    path = ROOT / f"training/activations/layer_{args.layer:02d}/real_coding_v1/{args.split}.pt"
    if not path.exists():
        raise SystemExit(f"missing activation file: {path}")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not hasattr(data, "shape") or len(data.shape) != 2:
        raise SystemExit("unexpected tensor schema")
    # Keep only scalar summaries; no output tensor is retained.
    rows = []
    for start in range(0, data.shape[0], args.chunk):
        x = data[start:start + args.chunk].float()
        norms = torch.linalg.vector_norm(x, dim=1)
        rows.append({
            "start": start,
            "count": int(x.shape[0]),
            "norm_mean": float(norms.mean()),
            "norm_median": float(norms.median()),
            "norm_p95": float(torch.quantile(norms, 0.95)),
            "abs_max": float(x.abs().max()),
        })
    out = ROOT / f"research/m22a_layer_analysis/results/activation_layer_{args.layer:02d}_{args.split}.json"
    out.write_text(json.dumps({"layer": args.layer, "split": args.split, "chunks": rows}, indent=2))
    del data
    print(out)


if __name__ == "__main__":
    main()
