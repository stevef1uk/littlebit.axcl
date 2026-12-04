#!/usr/bin/env python3
"""Independent compact-MLP reconstruction audit.

This deliberately does not call CompactMLP.forward(). It decodes packed arrays,
reimplements V1 arithmetic, and compares against retained teacher weights and
held-out activations. It writes only a new M22B result.
"""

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
sys.path.insert(0, str(ROOT))
from swiglu_fp32_simulator import load_teacher_weight
from guards import execute_guard, output_path

GAIN = 127.0 * 0.007843137718737125


def unpack_binary(a: np.ndarray, shape: tuple[int, int], device: torch.device) -> torch.Tensor:
    packed = torch.from_numpy(a.copy()).to(device=device, dtype=torch.int32)
    shifts = torch.arange(32, device=device, dtype=torch.int32)
    bits = ((packed.unsqueeze(-1) >> shifts) & 1).reshape(shape[0], -1)
    return (1 - 2 * bits[:, :shape[1]]).float().contiguous()


def residual_qdq(x: torch.Tensor, scale: float) -> torch.Tensor:
    def dynamic(y):
        positive = y.amax(dim=-1, keepdim=True).clamp_min(0)
        negative = (-y.amin(dim=-1, keepdim=True)).clamp_min(0)
        mult = torch.maximum(positive / (127 * scale), negative / (128 * scale)).clamp_min(1e-12)
        return torch.round(y / mult / scale).clamp(-128, 127) * scale * mult
    first = dynamic(x)
    return first + dynamic(x - first)


def projection(x, arrays, branch, scales, device):
    V = unpack_binary(arrays[f"{branch}_V_packed"], (3712, 5120), device)
    U = unpack_binary(arrays[f"{branch}_U_packed"], (13824, 3712), device)
    v2 = torch.from_numpy(arrays[f"{branch}_v2"].copy()).to(device).float()
    rank_scale = (
        torch.from_numpy(arrays[f"{branch}_v1"].copy()).to(device).float()
        * torch.from_numpy(arrays[f"{branch}_u2"].copy()).to(device).float()
    )
    u1 = torch.from_numpy(arrays[f"{branch}_u1"].copy()).to(device).float()
    vi = residual_qdq(x * v2, scales[0])
    ui = torch.round(((vi @ V.T) * GAIN) * rank_scale / scales[1]).clamp(-128, 127) * scales[1]
    return ((ui @ U.T) * GAIN) * u1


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
    rows = []
    for layer in args.layers:
        assert 1 <= layer <= 47
        directory = ROOT / f"models/littlebit_compact_v1/layer_{layer:02d}"
        manifest = json.loads((directory / "manifest.json").read_text())
        assert manifest["layer"] == layer and manifest["rank"] == 3712
        with np.load(directory / "weights.npz", allow_pickle=False) as arrays:
            x = torch.load(
                ROOT / f"training/activations/layer_{layer:02d}/real_coding_v1/{args.split}.pt",
                map_location="cpu", weights_only=True,
            )
            wg = load_teacher_weight(layer, "gate_proj")
            wu = load_teacher_weight(layer, "up_proj")
            wd = load_teacher_weight(layer, "down_proj")
            down = torch.from_numpy(arrays["down_packed"].copy()).to(device)
            scales = torch.from_numpy(arrays["down_scales"].copy()).to(device).float()
            low = (down & 15).to(torch.int16)
            high = (down >> 4).to(torch.int16)
            codes = torch.stack((low, high), -1).reshape(5120, 432, 32)
            codes = torch.where(codes >= 8, codes - 16, codes)
            down_weight = (codes.float() * scales.unsqueeze(-1)).reshape(5120, 13824)
            err = 0.0
            energy = 0.0
            cosine = 0.0
            exact = True
            with torch.inference_mode():
                for xb in x.split(args.batch):
                    xb = xb.to(device=device, dtype=torch.float32)
                    gate = projection(xb, arrays, "gate", manifest["gate_scales"], device)
                    up = projection(xb, arrays, "up", manifest["up_scales"], device)
                    hidden = F.silu(gate) * up
                    student = hidden @ down_weight.T
                    teacher = (F.silu(xb @ wg.T) * (xb @ wu.T)) @ wd.T
                    err += (student - teacher).square().sum().item()
                    energy += teacher.square().sum().item()
                    cosine += F.cosine_similarity(student, teacher, dim=-1).sum().item()
                    exact &= bool(torch.isfinite(student).all() and torch.isfinite(teacher).all())
                    del gate, up, hidden, student, teacher
            expected = json.loads(
                (ROOT / f"training/evaluation/layer_{layer:02d}/swiglu_joint_v1/complete_mlp_test_v1.json").read_text()
            )["splits"][args.split]["compensated_INT4_G32"]["relative_error"]
            measured = (err / energy) ** 0.5
            rows.append({"layer": layer, "split": args.split, "relative_l2": measured,
                         "expected_v1": expected, "absolute_delta": measured - expected,
                         "mean_cosine": cosine / len(x), "finite": exact,
                         "source_activation": str((ROOT / f"training/activations/layer_{layer:02d}/real_coding_v1/{args.split}.pt").relative_to(ROOT))})
            del x, wg, wu, wd, down_weight, codes, down, scales
            torch.cuda.empty_cache()
    out = output_path(f"independent_audit_{args.split}.json")
    out.write_text(json.dumps({"schema": "m22b_independent_audit_v1", "rows": rows}, indent=2))
    print(out)


if __name__ == "__main__":
    main()
