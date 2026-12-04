#!/usr/bin/env python3
"""Evaluate packed gate/up checkpoint substitutions with a frozen teacher down."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "LittleBit"))
from quantization.utils import quant_util  # noqa: F401
from quantization.functions import STEBinary
from quantization.modules.littlebit import LittleBitLinear
from quantization.utils.binary_packer import binary_unpacker


def load_teacher(layer: int, name: str) -> torch.Tensor:
    model_root = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"
    index = json.loads(
        (model_root / "model.safetensors.index.json").read_text()
    )["weight_map"]
    key = f"model.layers.{layer}.mlp.{name}_proj.weight"
    with safe_open(
        str(model_root / index[key]), framework="pt", device="cpu"
    ) as handle:
        return handle.get_tensor(key).float()


def load_packed(path: Path, device: torch.device) -> nn.Module:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["student"]
    rank = int(state["v1"].numel())
    module = nn.Linear(5120, 13824, bias=False, device="meta")
    module.__class__ = LittleBitLinear
    module.__quant_convert__(
        do_train=False,
        quant_func=STEBinary,
        split_dim=rank,
        eff_bit=None,
        residual=False,
        use_itq=False,
    )
    module = module.to_empty(device=device)
    for name in ("u1", "u2", "v1", "v2"):
        setattr(module, name, nn.Parameter(
            state[name].to(device=device, dtype=torch.float32),
            requires_grad=False,
        ))
    for name in ("U", "V"):
        shape = tuple(state[f"{name}_shape"].tolist())
        unpacked = binary_unpacker(
            state[f"{name}_packed"].to(device), shape
        ).float()
        setattr(module, name, nn.Parameter(unpacked, requires_grad=False))
    for name in ("_eff_bit_target", "_split_dim_final", "_eff_bit_actual"):
        setattr(module, name, state[name].to(device))
    module.do_train = True
    module._binarized = False
    module.eval()
    return module


def metrics(pred: torch.Tensor, target: torch.Tensor) -> dict:
    diff = pred - target
    token = diff.norm(dim=-1) / target.norm(dim=-1).clamp_min(1e-12)
    return {
        "relative_l2": float(
            diff.square().sum().div(target.square().sum()).sqrt()
        ),
        "mean_token_error": float(token.mean()),
        "p95_token_error": float(torch.quantile(token, 0.95)),
        "mean_cosine": float(
            F.cosine_similarity(pred, target, dim=-1).mean()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=4)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        raise SystemExit("Pass --execute to run the bounded diagnostic.")

    device = torch.device(args.device)
    data_dir = ROOT / (
        f"training/activations/layer_{args.layer:02d}/real_coding_v1"
    )
    inputs = torch.load(
        data_dir / f"{args.split}.pt", map_location="cpu", weights_only=True
    )
    gate_teacher = load_teacher(args.layer, "gate")
    up_teacher = load_teacher(args.layer, "up")
    down_teacher = load_teacher(args.layer, "down")
    base = ROOT / "research/m22c_energy_aware/results/training"
    gate_paths = {
        "v1": base / f"layer_{args.layer:02d}_gate_v1_global/best.pt",
        "token": base / f"layer_{args.layer:02d}_gate_token_normalized/best.pt",
    }
    up_paths = {
        "v1": base / f"layer_{args.layer:02d}_up_v1_global/best.pt",
        "token": base / f"layer_{args.layer:02d}_up_token_normalized/best.pt",
    }
    students = {
        "gate_v1": load_packed(gate_paths["v1"], device),
        "gate_token": load_packed(gate_paths["token"], device),
        "up_v1": load_packed(up_paths["v1"], device),
        "up_token": load_packed(up_paths["token"], device),
    }
    cases = {
        "v1_gate_v1_up": ("gate_v1", "up_v1"),
        "token_gate_v1_up": ("gate_token", "up_v1"),
        "v1_gate_token_up": ("gate_v1", "up_token"),
        "token_gate_token_up": ("gate_token", "up_token"),
    }
    sums = {
        name: {
            "hidden_diff": 0.0, "hidden_energy": 0.0,
            "mlp_diff": 0.0, "mlp_energy": 0.0,
            "hidden_cosine": 0.0, "mlp_cosine": 0.0, "count": 0,
        }
        for name in cases
    }
    with torch.inference_mode():
        for batch_cpu in inputs.split(args.batch_size):
            batch = batch_cpu.to(device)
            gate_target = batch @ gate_teacher.T.to(device)
            up_target = batch @ up_teacher.T.to(device)
            hidden_target = F.silu(gate_target) * up_target
            mlp_target = hidden_target @ down_teacher.T.to(device)
            for name, (gate_name, up_name) in cases.items():
                gate = students[gate_name](batch)
                up = students[up_name](batch)
                hidden = F.silu(gate) * up
                mlp = hidden @ down_teacher.T.to(device)
                row = sums[name]
                row["hidden_diff"] += (hidden - hidden_target).square().sum().item()
                row["hidden_energy"] += hidden_target.square().sum().item()
                row["mlp_diff"] += (mlp - mlp_target).square().sum().item()
                row["mlp_energy"] += mlp_target.square().sum().item()
                row["hidden_cosine"] += F.cosine_similarity(
                    hidden, hidden_target, dim=-1
                ).sum().item()
                row["mlp_cosine"] += F.cosine_similarity(
                    mlp, mlp_target, dim=-1
                ).sum().item()
                row["count"] += len(batch)
    rows = []
    for name, row in sums.items():
        rows.append({
            "layer": args.layer,
            "split": args.split,
            "case": name,
            "hidden": {
                "relative_l2": (row["hidden_diff"] / row["hidden_energy"]) ** 0.5,
                "mean_cosine": row["hidden_cosine"] / row["count"],
            },
            "mlp_original_down": {
                "relative_l2": (row["mlp_diff"] / row["mlp_energy"]) ** 0.5,
                "mean_cosine": row["mlp_cosine"] / row["count"],
            },
        })
    output = ROOT / (
        f"research/m22c_energy_aware/results/"
        f"packed_substitution_layer_{args.layer:02d}_{args.split}.json"
    )
    output.write_text(json.dumps({"schema": "m22c_packed_substitution_v1",
                                  "rows": rows}, indent=2))
    print(output)


if __name__ == "__main__":
    main()
