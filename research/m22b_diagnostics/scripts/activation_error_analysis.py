#!/usr/bin/env python3
"""Bounded activation/error distribution analysis for selected V1 layers."""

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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--layers", nargs="+", type=int, default=[4, 5, 6, 27, 42, 47])
    p.add_argument("--split", choices=("validation", "test"), default="test")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    execute_guard(args, min_mem_gib=4.0)
    device = torch.device(args.device)
    output = []
    for layer in args.layers:
        directory = ROOT / f"models/littlebit_compact_v1/layer_{layer:02d}"
        manifest = json.loads((directory / "manifest.json").read_text())
        x = torch.load(ROOT / f"training/activations/layer_{layer:02d}/real_coding_v1/{args.split}.pt",
                       map_location="cpu", weights_only=True).float()
        wg, wu = load_teacher_weight(layer, "gate_proj"), load_teacher_weight(layer, "up_proj")
        # Per-channel moments are accumulated without retaining output tensors.
        n = 0
        sum_x2 = torch.zeros(5120, dtype=torch.float64)
        sum_x4 = torch.zeros(5120, dtype=torch.float64)
        token_norms, token_errors, token_cos = [], [], []
        gate_errors, up_errors = [], []
        teacher_energy = []
        with np.load(directory / "weights.npz", allow_pickle=False) as arrays, torch.inference_mode():
            for xb_cpu in x.split(args.batch):
                xb = xb_cpu.to(device)
                sum_x2 += xb.double().square().sum(0).cpu()
                sum_x4 += xb.double().pow(4).sum(0).cpu()
                gate_t, up_t = xb @ wg.T, xb @ wu.T
                gate_s = projection(xb, arrays, "gate", manifest["gate_scales"], device)
                up_s = projection(xb, arrays, "up", manifest["up_scales"], device)
                hidden_t = F.silu(gate_t) * up_t
                hidden_s = F.silu(gate_s) * up_s
                token_norms.append(torch.linalg.vector_norm(xb, dim=1).cpu())
                token_errors.append(torch.linalg.vector_norm(hidden_s - hidden_t, dim=1).cpu() /
                                    torch.linalg.vector_norm(hidden_t, dim=1).clamp_min(1e-12).cpu())
                token_cos.append(F.cosine_similarity(hidden_s, hidden_t, dim=1).cpu())
                gate_errors.append(torch.linalg.vector_norm(gate_s - gate_t, dim=1).cpu())
                up_errors.append(torch.linalg.vector_norm(up_s - up_t, dim=1).cpu())
                teacher_energy.append(hidden_t.square().sum(1).cpu())
                n += len(xb)
        norms = torch.cat(token_norms)
        errors = torch.cat(token_errors)
        cos = torch.cat(token_cos)
        energies = torch.cat(teacher_energy)
        order = torch.argsort(energies, descending=True)
        result = {
            "layer": layer, "split": args.split, "tokens": n,
            "activation_norm_percentiles": {str(q): float(torch.quantile(norms, q / 100)) for q in (1, 5, 25, 50, 75, 95, 99)},
            "token_relative_l2": {k: float(v) for k, v in zip(("mean", "median", "p95", "p99", "max"),
                (errors.mean(), errors.median(), torch.quantile(errors, .95), torch.quantile(errors, .99), errors.max()))},
            "token_cosine": {k: float(v) for k, v in zip(("mean", "median", "p05"),
                (cos.mean(), cos.median(), torch.quantile(cos, .05)))},
            "error_excluding_high_energy": {
                f"top_{pct}_excluded": float(errors[order[int(n * pct / 100):]].mean())
                for pct in (1, 5)
            },
            "channel_rms_mean": float(torch.sqrt(sum_x2 / n).mean()),
            "channel_rms_p99": float(torch.quantile(torch.sqrt(sum_x2 / n), .99)),
            "channel_kurtosis_mean": round(
                float(((sum_x4 / n) / (sum_x2 / n).clamp_min(1e-30).square()).mean()),
                6,
            ),
            "teacher_energy_top_1pct_fraction": float(energies[order[:max(1, n // 100)]].sum() / energies.sum()),
            "source": str((ROOT / f"training/activations/layer_{layer:02d}/real_coding_v1/{args.split}.pt").relative_to(ROOT)),
        }
        output.append(result)
        del x, wg, wu
        torch.cuda.empty_cache()
    out = output_path(f"activation_error_{args.split}.json")
    out.write_text(json.dumps({"schema": "m22b_activation_error_v1", "rows": output}, indent=2))
    print(out)


if __name__ == "__main__":
    main()
