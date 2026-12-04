#!/usr/bin/env python3
"""Bounded CPU diagnostics for genuinely four-level M22M initialization."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

CODEBOOK = torch.tensor((-3.0, -1.0, 1.0, 3.0))


def load_teacher(root: Path, branch: str) -> torch.Tensor:
    model = root / "checkpoints/Qwen2.5-Coder-14B-Instruct"
    index = json.loads((model / "model.safetensors.index.json").read_text())
    key = f"model.layers.42.mlp.{branch}_proj.weight"
    with safe_open(str(model / index["weight_map"][key]), framework="pt", device="cpu") as handle:
        return handle.get_tensor(key).float()


def load_latent(path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    latent = checkpoint.get("latent_parameters", checkpoint.get("latent"))
    return {name: value.float() for name, value in latent.items()}


def quantize4(values: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    normalized = values / scale
    indices = (normalized.unsqueeze(-1) - CODEBOOK).abs().argmin(dim=-1)
    quantized = CODEBOOK[indices] * scale
    return quantized, indices


def metric(pred: torch.Tensor, target: torch.Tensor) -> dict:
    diff = pred - target
    return {
        "relative_l2": float(diff.square().sum().div(target.square().sum()).sqrt()),
        "cosine": float(F.cosine_similarity(pred, target, dim=-1).mean()),
    }


def stats(values: torch.Tensor, code_indices: torch.Tensor | None = None) -> dict:
    sample = values.reshape(-1)
    if sample.numel() > 1_000_000:
        sample = sample[:: (sample.numel() // 1_000_000) + 1]
    result = {
        "min": float(sample.min()),
        "max": float(sample.max()),
        "std": float(sample.std()),
        "abs_quantiles": {
            q: float(torch.quantile(sample.abs(), q))
            for q in (0.5, 0.9, 0.95, 0.99, 0.999)
        },
        "ste_active_fraction": float(((sample > -3) & (sample < 3)).float().mean()),
    }
    if code_indices is not None:
        counts = torch.bincount(code_indices.reshape(-1), minlength=4)
        result["code_counts"] = counts.tolist()
        result["code_fractions"] = (counts / code_indices.numel()).tolist()
    return result


def row_scale(values: torch.Tensor, percentile: float = 0.95) -> torch.Tensor:
    return torch.quantile(values.abs(), percentile, dim=1, keepdim=True).clamp_min(1e-8) / 3.0


def evaluate_factor(
    x: torch.Tensor,
    teacher_output: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    v2: torch.Tensor | None = None,
    u1: torch.Tensor | None = None,
) -> tuple[dict, dict]:
    v2 = torch.ones(1, x.shape[1]) if v2 is None else v2
    u1 = torch.ones(1, u.shape[0]) if u1 is None else u1
    output = ((x * v2) @ v.t()) @ u.t()
    output = output * u1
    return metric(output, teacher_output), {"output_norm": float(output.norm())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/workspace")
    parser.add_argument("--rows", type=int, default=16)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    data = root / "research/m22c_energy_aware/results/m22h/regenerated/layers/layer_42/real_coding_v1"
    x = torch.load(data / "validation.pt", map_location="cpu", weights_only=True).float()[:args.rows]
    branches = {
        "gate": {
            "teacher": load_teacher(root, "gate"),
            "latent": load_latent(root / "research/m22c_energy_aware/results/m22l/layer_42_binary_u_2bit_v_gate/best_training.pt"),
            "fp": torch.load(root / "research/m22c_energy_aware/results/m22i/layer_42_fp_controls_v2/gate_activation_fit_rank3712.pt", map_location="cpu", weights_only=True),
        },
        "up": {
            "teacher": load_teacher(root, "up"),
            "latent": load_latent(root / "research/m22c_energy_aware/results/m22l/layer_42_binary_u_2bit_v_up/best_training.pt"),
            "fp": torch.load(root / "research/m22c_energy_aware/results/m22i/layer_42_fp_controls_v2/up_activation_fit_rank3712.pt", map_location="cpu", weights_only=True),
        },
    }
    results = {"rows": args.rows, "branches": {}}
    for branch, item in branches.items():
        target = x @ item["teacher"].t()
        latent = item["latent"]
        u = torch.where(latent["U"] >= 0, 1.0, -1.0)
        v = torch.where(latent["V"] >= 0, 1.0, -1.0)
        baseline_pred = ((((x * latent["v2"]) @ v.t()) *
                          (latent["v1"] * latent["u2"])) @ u.t()) * latent["u1"]
        branch_results = {
            "A_collapsed_m22l": {
                "activation": metric(baseline_pred, target),
                "V": stats(latent["V"], (latent["V"] >= 0).long()),
            }
        }

        # B: retain binary U, but fit one positive scale per V latent row.
        scale = row_scale(latent["V"])
        qv, codes = quantize4(latent["V"], scale)
        pred_b = ((((x * latent["v2"]) @ qv.t()) *
                   (latent["v1"] * latent["u2"])) @ u.t()) * latent["u1"]
        branch_results["B_row_normalized_four_level"] = {
            "activation": metric(pred_b, target),
            "V": stats(latent["V"] / scale, codes),
            "scale_quantiles": {q: float(torch.quantile(scale, q)) for q in (0.0, 0.5, 0.95, 1.0)},
        }

        # C: a representative mixed-codebook basis experiment. A product-preserving
        # 45-degree rotation is applied independently to each latent pair.
        rank = latent["U"].shape[1]
        even = torch.arange(0, rank - 1, 2)
        odd = even + 1
        ue = latent["U"][:, even]
        uo = latent["U"][:, odd]
        # Fold the original latent scale product into V before rotation so the
        # transformed pair preserves U diag(v1*u2) V in real arithmetic.
        t = latent["v1"] * latent["u2"]
        ve = t[:, even].t() * latent["V"][even, :]
        vo = t[:, odd].t() * latent["V"][odd, :]
        inv_sqrt2 = 2.0 ** -0.5
        ur0, ur1 = (ue + uo) * inv_sqrt2, (-ue + uo) * inv_sqrt2
        vr0, vr1 = (ve + vo) * inv_sqrt2, (-ve + vo) * inv_sqrt2
        ur = torch.empty_like(latent["U"])
        vr = torch.empty_like(latent["V"])
        ur[:, even], ur[:, odd] = ur0, ur1
        vr[even, :], vr[odd, :] = vr0, vr1
        uq = torch.where(ur >= 0, 1.0, -1.0)
        vscale = row_scale(vr)
        vq, vcodes = quantize4(vr, vscale)
        uscale = torch.quantile(ur.abs(), 0.95, dim=1, keepdim=True).clamp_min(1e-8)
        pred_c = (((x * latent["v2"]) @ vq.t()) @ uq.t())
        pred_c = pred_c * (latent["u1"] * uscale.t())
        branch_results["C_block_rotation_mixed_codebook"] = {
            "activation": metric(pred_c, target),
            "V": stats(vr / vscale, vcodes),
            "rotation": "independent 45-degree rotations of latent pairs",
        }

        # D: truncate the activation-fitted FP32 rank-3712 factors to rank 2912
        # and fit row scales directly into the existing scale-vector slots.
        fp_u = item["fp"]["left"][:, :rank]
        fp_v = item["fp"]["right"][:rank, :]
        uscale = torch.quantile(fp_u.abs(), 0.95, dim=1, keepdim=True).clamp_min(1e-8)
        vscale_d = row_scale(fp_v)
        qu, ucodes = quantize4(fp_u, uscale)
        qv_d, vcodes_d = quantize4(fp_v, vscale_d)
        pred_d = (x @ (qv_d / vscale_d).t())
        pred_d = (pred_d * vscale_d.squeeze(1)) @ (qu / uscale).t()
        pred_d = pred_d * uscale.t()
        branch_results["D_activation_fitted_fp32_four_level"] = {
            "activation": metric(pred_d, target),
            "U": stats(fp_u / uscale, ucodes),
            "V": stats(fp_v / vscale_d, vcodes_d),
            "scale_quantiles": {
                "U": {q: float(torch.quantile(uscale, q)) for q in (0.0, 0.5, 0.95, 1.0)},
                "V": {q: float(torch.quantile(vscale_d, q)) for q in (0.0, 0.5, 0.95, 1.0)},
            },
        }
        results["branches"][branch] = branch_results

    out = root / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "schema": "m22m_cpu_initialization_experiments_v1",
        "codebook": [-3.0, -1.0, 1.0, 3.0],
        "outer_thresholds": [-2.0, 2.0],
        "tie_rule": "torch.argmin selects lowest code index",
        "results": results,
    }, indent=2) + "\n")
    print(out)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
