#!/usr/bin/env python3
"""Layer-42 M22L functional substitutions with a frozen teacher down weight."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "LittleBit"))
from quantization.functions import STEBinary

CODEBOOK = torch.tensor((-3.0, -1.0, 1.0, 3.0))


def teacher_weight(branch: str, device: torch.device) -> torch.Tensor:
    model = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"
    index = json.loads((model / "model.safetensors.index.json").read_text())
    key = f"model.layers.42.mlp.{branch}_proj.weight"
    with safe_open(
        str(model / index["weight_map"][key]), framework="pt", device="cpu"
    ) as handle:
        return handle.get_tensor(key).float().to(device)


def quant2(x: torch.Tensor) -> torch.Tensor:
    indices = (x.unsqueeze(-1) - CODEBOOK.to(x.device)).abs().argmin(dim=-1)
    return CODEBOOK.to(x.device)[indices]


def load_latent(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    latent = checkpoint.get("latent_parameters", checkpoint.get("latent"))
    if latent is None:
        raise ValueError(f"no latent parameters in {path}")
    return {name: value.to(device=device, dtype=torch.float32) for name, value in latent.items()}


def forward(x: torch.Tensor, latent: dict[str, torch.Tensor], mixed: bool) -> torch.Tensor:
    uq = STEBinary(latent["U"])
    vq = quant2(latent["V"]) if mixed else STEBinary(latent["V"])
    return ((((x * latent["v2"]) @ vq.t()) *
             (latent["v1"] * latent["u2"])) @ uq.t()) * latent["u1"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not args.execute:
        raise SystemExit("Pass --execute.")

    device = torch.device("cuda:0")
    data = ROOT / "research/m22c_energy_aware/results/m22h/regenerated/layers/layer_42/real_coding_v1"
    validation = torch.load(data / "validation.pt", map_location="cpu", weights_only=True).float()
    gate_teacher = teacher_weight("gate", device)
    up_teacher = teacher_weight("up", device)
    down_teacher = teacher_weight("down", device)

    paths = {
        "historical_gate": ROOT / "research/m22c_energy_aware/results/m22j/layer_42_historical_gate/best_training.pt",
        "historical_up": ROOT / "research/m22c_energy_aware/results/m22j/layer_42_historical_up/best_training.pt",
        "mixed_gate": ROOT / "research/m22c_energy_aware/results/m22l/layer_42_binary_u_2bit_v_gate/best_training.pt",
        "mixed_up": ROOT / "research/m22c_energy_aware/results/m22l/layer_42_binary_u_2bit_v_up/best_training.pt",
        "binary_rank3328_gate": ROOT / "research/m22c_energy_aware/results/m22l/layer_42_binary_rank3328_gate/best_training.pt",
        "binary_rank4096_gate": ROOT / "research/m22c_energy_aware/results/m22l/layer_42_binary_rank4096_gate/best_training.pt",
        "binary_rank3328_up": ROOT / "research/m22c_energy_aware/results/m22l/layer_42_binary_rank3328_up/best_training.pt",
        "binary_rank4096_up": ROOT / "research/m22c_energy_aware/results/m22l/layer_42_binary_rank4096_up/best_training.pt",
    }
    latents = {name: load_latent(path, device) for name, path in paths.items()}
    cases = {
        "A_historical_gate_historical_up": ("historical_gate", "historical_up", False, False),
        "B_mixed_gate_historical_up": ("mixed_gate", "historical_up", True, False),
        "C_historical_gate_mixed_up": ("historical_gate", "mixed_up", False, True),
        "D_mixed_gate_mixed_up": ("mixed_gate", "mixed_up", True, True),
        "E_binary_gate3328_up4096": ("binary_rank3328_gate", "binary_rank4096_up", False, False),
        "F_binary_gate4096_up3328": ("binary_rank4096_gate", "binary_rank3328_up", False, False),
    }
    sums = {
        name: {"hidden_diff": 0.0, "hidden_energy": 0.0,
               "mlp_diff": 0.0, "mlp_energy": 0.0,
               "hidden_cosine": 0.0, "mlp_cosine": 0.0, "count": 0}
        for name in cases
    }

    with torch.inference_mode():
        for batch_cpu in validation.split(args.batch_size):
            x = batch_cpu.to(device)
            gate_target = x @ gate_teacher.t()
            up_target = x @ up_teacher.t()
            hidden_target = F.silu(gate_target) * up_target
            mlp_target = hidden_target @ down_teacher.t()
            for name, (gate_name, up_name, gate_mixed, up_mixed) in cases.items():
                gate = forward(x, latents[gate_name], gate_mixed)
                up = forward(x, latents[up_name], up_mixed)
                hidden = F.silu(gate) * up
                mlp = hidden @ down_teacher.t()
                row = sums[name]
                row["hidden_diff"] += (hidden - hidden_target).square().sum().item()
                row["hidden_energy"] += hidden_target.square().sum().item()
                row["mlp_diff"] += (mlp - mlp_target).square().sum().item()
                row["mlp_energy"] += mlp_target.square().sum().item()
                row["hidden_cosine"] += F.cosine_similarity(hidden, hidden_target, dim=-1).sum().item()
                row["mlp_cosine"] += F.cosine_similarity(mlp, mlp_target, dim=-1).sum().item()
                row["count"] += len(x)

    rows = []
    for name, row in sums.items():
        rows.append({
            "case": name,
            "split": "validation",
            "hidden": {
                "relative_l2": (row["hidden_diff"] / row["hidden_energy"]) ** 0.5,
                "cosine": row["hidden_cosine"] / row["count"],
            },
            "mlp_frozen_teacher_down": {
                "relative_l2": (row["mlp_diff"] / row["mlp_energy"]) ** 0.5,
                "cosine": row["mlp_cosine"] / row["count"],
            },
        })
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "schema": "m22l_functional_substitution_v1",
        "layer": 42,
        "down": "frozen teacher FP32 down projection",
        "rows": rows,
    }, indent=2) + "\n")
    print(output)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
