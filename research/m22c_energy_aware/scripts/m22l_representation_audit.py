#!/usr/bin/env python3
"""Audit retained M22L and historical factor latents without model execution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

CODEBOOK = torch.tensor((-3.0, -1.0, 1.0, 3.0))


def audit_checkpoint(path: Path, representation: str) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    latent = checkpoint.get("latent_parameters", checkpoint.get("latent"))
    result = {
        "path": str(path),
        "schema": checkpoint.get("schema"),
        "step": checkpoint.get("step"),
        "representation": representation,
        "factors": {},
        "scales": {},
    }
    quantile_values = {}
    for name in ("U", "V"):
        value = latent[name].float()
        sample = value.reshape(-1)
        if sample.numel() > 1_000_000:
            sample = sample[:: (sample.numel() // 1_000_000) + 1]
        quantile_values[name] = sample
        if representation == "mixed" and name == "V":
            codes = (value.unsqueeze(-1) - CODEBOOK).abs().argmin(dim=-1)
            counts = torch.bincount(codes.reshape(-1), minlength=4)
            result["factors"][name] = {
                "shape": list(value.shape),
                "quantized_code_counts": counts.tolist(),
                "quantized_code_fractions": (counts / value.numel()).tolist(),
                "latent_quantiles": {
                    q: float(torch.quantile(sample, q))
                    for q in (0.0, 0.01, 0.5, 0.99, 1.0)
                },
                "ste_active_fraction": float(((value > -3) & (value < 3)).float().mean()),
            }
        else:
            signs = torch.where(value >= 0, 1, -1)
            counts = torch.bincount((signs.reshape(-1) > 0).long(), minlength=2)
            result["factors"][name] = {
                "shape": list(value.shape),
                "sign_minus_fraction": float((signs < 0).float().mean()),
                "sign_plus_fraction": float((signs > 0).float().mean()),
                "latent_quantiles": {
                    q: float(torch.quantile(sample, q))
                    for q in (0.0, 0.01, 0.5, 0.99, 1.0)
                },
                "ste_active_fraction": float(((value > -1) & (value < 1)).float().mean()),
            }
    for name in ("u1", "u2", "v1", "v2"):
        value = latent[name].float()
        sample = value.reshape(-1)
        result["scales"][name] = {
            "shape": list(value.shape),
            "quantiles": {q: float(torch.quantile(sample, q)) for q in (0.0, 0.5, 0.99, 1.0)},
            "mean_abs": float(value.abs().mean()),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    entries = [
        ("historical_gate", root / "research/m22c_energy_aware/results/m22j/layer_42_historical_gate/best_training.pt", "binary"),
        ("historical_up", root / "research/m22c_energy_aware/results/m22j/layer_42_historical_up/best_training.pt", "binary"),
        ("mixed_gate", root / "research/m22c_energy_aware/results/m22l/layer_42_binary_u_2bit_v_gate/best_training.pt", "mixed"),
        ("mixed_up", root / "research/m22c_energy_aware/results/m22l/layer_42_binary_u_2bit_v_up/best_training.pt", "mixed"),
    ]
    results = {name: audit_checkpoint(path, representation) for name, path, representation in entries}
    out = root / args.output
    out.write_text(json.dumps({"schema": "m22l_representation_audit_v1", "results": results}, indent=2) + "\n")
    print(out)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
