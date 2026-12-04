#!/usr/bin/env python3
"""Bounded CPU weight-spectrum preparation; never runs without --execute."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "training"))
import swiglu_fp32_simulator as simulator
from guards import execute_guard, output_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--layers", nargs="+", type=int, default=[4, 5, 6, 27, 42, 47])
    p.add_argument("--q", type=int, default=64, help="randomized SVD rank; keep small")
    p.add_argument("--niter", type=int, default=2)
    p.add_argument("--device", default="cpu")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    execute_guard(args, min_mem_gib=8.0)
    torch.set_num_threads(1)
    simulator.DEVICE = "cpu"
    rows = []
    for layer in args.layers:
        for branch in ("gate_proj", "up_proj"):
            weight = simulator.load_teacher_weight(layer, branch).to("cpu")
            # torch.svd_lowrank avoids a full dense SVD but still needs a bounded
            # matrix and workspace; record this explicitly as an approximation.
            with torch.inference_mode():
                _, singular, _ = torch.svd_lowrank(weight, q=args.q, niter=args.niter)
            energy = singular.square()
            rows.append({
                "layer": layer, "branch": branch, "shape": list(weight.shape),
                "q": args.q, "niter": args.niter,
                "singular_values": singular.tolist(),
                "captured_energy_fraction": float(energy.sum() / weight.square().sum()),
                "method": "torch.svd_lowrank_cpu",
                "limitation": "truncated randomized spectrum; not a full effective-rank proof",
            })
            del weight, singular
    out = output_path("rank_suitability.json")
    out.write_text(json.dumps({"schema": "m22b_rank_suitability_v1", "rows": rows}, indent=2))
    print(out)


if __name__ == "__main__":
    main()
