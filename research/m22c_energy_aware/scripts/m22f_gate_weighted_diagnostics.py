#!/usr/bin/env python3
"""Explain gate-driven SwiGLU differences in the independent checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from packed_gate_up_substitution import load_packed, load_teacher

ROOT = Path(__file__).resolve().parents[3]
DEVICE = torch.device("cuda:0")


def main() -> None:
    base = ROOT / "research/m22c_energy_aware/results/m22f/projections"
    models = {
        "A": (base / "A_gate/best.pt", base / "A_up/best.pt"),
        "B": (base / "B_gate/best.pt", base / "A_up/best.pt"),
        "C": (base / "A_gate/best.pt", base / "C_up/best.pt"),
        "D": (base / "D_gate/best.pt", base / "D_up/best.pt"),
    }
    gate = load_teacher(4, "gate").to(DEVICE)
    up = load_teacher(4, "up").to(DEVICE)
    results = {}
    for split in ("validation", "test"):
        inputs = torch.load(
            ROOT / f"training/activations/layer_04/real_coding_v1/{split}.pt",
            weights_only=True,
        )
        split_results = {}
        for config, (gate_path, up_path) in models.items():
            gs = load_packed(gate_path, DEVICE)
            us = load_packed(up_path, DEVICE)
            totals = {
                "gate_sq": 0.0, "weighted_up_sq": 0.0,
                "weighted_deriv_sq": 0.0, "gate_energy": 0.0,
                "nonlinear_gate_sq": 0.0, "nonlinear_up_sq": 0.0,
                "combined_sq": 0.0, "teacher_hidden_sq": 0.0,
                "gate_up_dot": 0.0, "gate_norm": 0.0, "up_norm": 0.0,
                "interaction_sq": 0.0, "a_sq": 0.0, "b_sq": 0.0,
                "combined_contrib_sq": 0.0, "count": 0,
            }
            with torch.inference_mode():
                for batch_cpu in inputs.split(64):
                    x = batch_cpu.to(DEVICE)
                    gt, ut = x @ gate.T, x @ up.T
                    gs_out, us_out = gs(x), us(x)
                    e = gs_out - gt
                    eu = us_out - ut
                    silu_t = F.silu(gt)
                    hidden_t = silu_t * ut
                    hidden_gate = F.silu(gs_out) * ut
                    hidden_up = silu_t * us_out
                    hidden_both = F.silu(gs_out) * us_out
                    deriv = torch.sigmoid(gt) * (1 + gt * (1 - torch.sigmoid(gt)))
                    # The gate contribution is evaluated in the local
                    # first-order SwiGLU decomposition around teacher values.
                    a = (F.silu(gs_out) - silu_t) * ut
                    b = silu_t * eu
                    interaction = (F.silu(gs_out) - silu_t) * eu
                    row = totals
                    row["gate_sq"] += e.square().sum().item()
                    row["weighted_up_sq"] += (e * ut).square().sum().item()
                    row["weighted_deriv_sq"] += (e * deriv * ut).square().sum().item()
                    row["gate_energy"] += gt.square().sum().item()
                    row["nonlinear_gate_sq"] += (hidden_gate - hidden_t).square().sum().item()
                    row["nonlinear_up_sq"] += (hidden_up - hidden_t).square().sum().item()
                    row["combined_sq"] += (hidden_both - hidden_t).square().sum().item()
                    row["teacher_hidden_sq"] += hidden_t.square().sum().item()
                    row["gate_up_dot"] += (e * eu).sum().item()
                    row["gate_norm"] += e.square().sum().item()
                    row["up_norm"] += eu.square().sum().item()
                    row["interaction_sq"] += interaction.square().sum().item()
                    row["a_sq"] += a.square().sum().item()
                    row["b_sq"] += b.square().sum().item()
                    row["combined_contrib_sq"] += (a + b + interaction).square().sum().item()
                    row["count"] += len(x)
            r = totals
            denom = max(r["teacher_hidden_sq"], 1e-30)
            split_results[config] = {
                "gate_relative_l2": (r["gate_sq"] / max(r["gate_energy"], 1e-30)) ** 0.5,
                "gate_up_weighted_relative_l2": (
                    r["weighted_up_sq"] / denom
                ) ** 0.5,
                "gate_derivative_up_weighted_relative_l2": (
                    r["weighted_deriv_sq"] / denom
                ) ** 0.5,
                "nonlinear_gate_substitution_relative_l2": (
                    r["nonlinear_gate_sq"] / denom
                ) ** 0.5,
                "nonlinear_up_substitution_relative_l2": (
                    r["nonlinear_up_sq"] / denom
                ) ** 0.5,
                "combined_relative_l2": (r["combined_sq"] / denom) ** 0.5,
                "gate_up_error_cosine": r["gate_up_dot"] / (
                    max(r["gate_norm"] * r["up_norm"], 1e-30) ** 0.5
                ),
                "interaction_relative_l2": (r["interaction_sq"] / denom) ** 0.5,
                "first_order_gate_relative_l2": (r["a_sq"] / denom) ** 0.5,
                "first_order_up_relative_l2": (r["b_sq"] / denom) ** 0.5,
                "first_order_combined_relative_l2": (
                    r["combined_contrib_sq"] / denom
                ) ** 0.5,
            }
            del gs, us
            torch.cuda.empty_cache()
        results[split] = split_results
    output = ROOT / "research/m22c_energy_aware/results/m22f_gate_weighted_diagnostics.json"
    output.write_text(json.dumps(results, indent=2))
    print(output)


if __name__ == "__main__":
    main()
