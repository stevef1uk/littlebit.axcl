#!/usr/bin/env python3
"""Gate/up cross-substitution experiment for layers 5, 6 and 42."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "training"))
from swiglu_fp32_simulator import load_teacher_weight
from audit_compact_mlp import projection
from guards import execute_guard, output_path


def metric(pred, target):
    return {
        "relative_l2": float((pred - target).square().sum().div(target.square().sum()).sqrt()),
        "mean_cosine": float(F.cosine_similarity(pred, target, dim=-1).mean()),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--layers", nargs="+", type=int, default=[5, 6, 42])
    p.add_argument("--split", choices=("validation", "test"), default="test")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--down", choices=("original", "compensated"), default="original")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    execute_guard(args, min_mem_gib=4.0)
    torch.set_grad_enabled(False)
    device = torch.device(args.device)
    rows = []
    for layer in args.layers:
        data = torch.load(ROOT / f"training/activations/layer_{layer:02d}/real_coding_v1/{args.split}.pt",
                          map_location="cpu", weights_only=True)
        wg, wu = (load_teacher_weight(layer, name) for name in ("gate_proj", "up_proj"))
        directory = ROOT / f"models/littlebit_compact_v1/layer_{layer:02d}"
        manifest = json.loads((directory / "manifest.json").read_text())
        arrays = np.load(directory / "weights.npz", allow_pickle=False)
        wd = load_teacher_weight(layer, "down_proj")
        if args.down == "compensated":
            raise SystemExit("compensated down substitution requires retained dense checkpoint")
        cases = {
            "original_original": ("original", "original"),
            "binary_original": ("binary", "original"),
            "original_binary": ("original", "binary"),
            "binary_binary": ("binary", "binary"),
        }
        accum = {name: {"hidden": [], "mlp": []} for name in cases}
        for xb_cpu in data.split(args.batch):
            xb = xb_cpu.to(device)
            gt, ut = xb @ wg.T, xb @ wu.T
            for name, (g, u) in cases.items():
                gate = gt if g == "original" else projection(
                    xb, arrays, "gate", manifest["gate_scales"], device
                )
                up = ut if u == "original" else projection(
                    xb, arrays, "up", manifest["up_scales"], device
                )
                hidden = F.silu(gate) * up
                accum[name]["hidden"].append(hidden.cpu())
                accum[name]["mlp"].append((hidden @ wd.T).cpu())
        data_device = data.to(device)
        target_h = F.silu(data_device @ wg.T) * (data_device @ wu.T)
        target_m = (target_h @ wd.T).cpu()
        target_h = target_h.cpu()
        for name in cases:
            rows.append({"layer": layer, "case": name, "split": args.split,
                         "hidden": metric(torch.cat(accum[name]["hidden"]), target_h),
                         "mlp_original_down": metric(torch.cat(accum[name]["mlp"]), target_m),
                         "down": args.down})
        arrays.close()
        del data, wg, wu, wd
        torch.cuda.empty_cache()
    out = output_path(f"cross_substitution_{args.split}.json")
    out.write_text(json.dumps({"schema": "m22b_cross_substitution_v1", "rows": rows}, indent=2))
    print(out)


if __name__ == "__main__":
    main()
