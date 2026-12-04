#!/usr/bin/env python3
"""Streaming layer-42 activation-residual spectrum for the deployed V1 arithmetic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

GAIN = 127.0 * 0.007843137718737125
HIDDEN = 5120
INTERMEDIATE = 13824
RANK = 3712


def load_teacher(root: Path, branch: str, device: torch.device) -> torch.Tensor:
    model = root / "checkpoints/Qwen2.5-Coder-14B-Instruct"
    index = json.loads((model / "model.safetensors.index.json").read_text())
    key = f"model.layers.42.mlp.{branch}_proj.weight"
    with safe_open(str(model / index["weight_map"][key]), framework="pt", device="cpu") as handle:
        return handle.get_tensor(key).float().to(device)


def load_student(root: Path, branch: str, device: torch.device) -> dict[str, torch.Tensor]:
    path = root / f"research/m22c_energy_aware/results/m22j/layer_42_historical_{branch}/best_training.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    latent = checkpoint["latent_parameters"]
    return {
        "U": torch.where(latent["U"] >= 0, 1.0, -1.0).to(device),
        "V": torch.where(latent["V"] >= 0, 1.0, -1.0).to(device),
        "u1": latent["u1"].to(device),
        "u2": latent["u2"].to(device),
        "v1": latent["v1"].to(device),
        "v2": latent["v2"].to(device),
    }


def static_qdq(x: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.round(x / scale).clamp(-128, 127) * scale


def dynamic_qdq(x: torch.Tensor, scale: float) -> torch.Tensor:
    positive = x.amax(dim=-1, keepdim=True).clamp_min(0)
    negative = (-x.amin(dim=-1, keepdim=True)).clamp_min(0)
    multiplier = torch.maximum(
        positive / (127.0 * scale),
        negative / (128.0 * scale),
    ).clamp_min(1e-12)
    return static_qdq(x / multiplier, scale) * multiplier


def residual_qdq(x: torch.Tensor, scale: float) -> torch.Tensor:
    first = dynamic_qdq(x, scale)
    return first + dynamic_qdq(x - first, scale)


@torch.inference_mode()
def student_forward(x: torch.Tensor, student: dict[str, torch.Tensor], scales: list[float]) -> torch.Tensor:
    vi = residual_qdq(x * student["v2"], scales[0])
    vo = (vi @ student["V"].t()) * GAIN
    ui = static_qdq(vo * (student["v1"] * student["u2"]), scales[1])
    uo = (ui @ student["U"].t()) * GAIN
    return uo * student["u1"]


@torch.inference_mode()
def residual_batch(
    x_cpu: torch.Tensor,
    teacher: torch.Tensor,
    student: dict[str, torch.Tensor],
    scales: list[float],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x_cpu.to(device)
    target = x @ teacher.t()
    pred = student_forward(x, student, scales)
    return (target - pred).float(), target.float(), x.float()


def spectrum(
    rows: torch.Tensor,
    teacher: torch.Tensor,
    student: dict[str, torch.Tensor],
    scales: list[float],
    device: torch.device,
    omega: torch.Tensor,
    batch_size: int,
    basis_vh: torch.Tensor | None = None,
) -> tuple[dict, torch.Tensor]:
    n = len(rows)
    l = omega.shape[1]
    projected = torch.empty((n, l), dtype=torch.float32)
    residual_norm = torch.empty(n, dtype=torch.float64)
    teacher_norm = torch.empty(n, dtype=torch.float64)
    residual_energy = 0.0
    teacher_energy = 0.0
    cross = 0.0
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        residual, target, _ = residual_batch(rows[start:stop], teacher, student, scales, device)
        residual_energy += float(residual.square().sum())
        teacher_energy += float(target.square().sum())
        cross += float((residual * target).sum())
        residual_norm[start:stop] = residual.norm(dim=-1).double().cpu()
        teacher_norm[start:stop] = target.norm(dim=-1).double().cpu()
        projected[start:stop] = (residual @ omega).cpu()
    q, _ = torch.linalg.qr(projected, mode="reduced")
    b = torch.zeros((l, INTERMEDIATE), device=device, dtype=torch.float32)
    projected_energy = 0.0
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        residual, _, _ = residual_batch(rows[start:stop], teacher, student, scales, device)
        q_batch = q[start:stop].to(device)
        b.add_(q_batch.t() @ residual)
        if basis_vh is not None:
            projected_energy += float((residual @ basis_vh.t()).square().sum())
    _, singular, vh = torch.linalg.svd(b, full_matrices=False)
    singular = singular.cpu()
    energy = singular.square()
    total_spectrum_energy = float(energy.sum())
    ranks = [16, 32, 64, 128, 256, 512, 1024]
    captured = {
        str(rank): float(energy[: min(rank, len(energy))].sum() / max(total_spectrum_energy, 1e-30))
        for rank in ranks
    }
    bins = [0.0, 0.5, 0.9, 0.99, 1.0]
    order = torch.argsort(teacher_norm)
    bin_metrics = []
    for low, high in zip(bins[:-1], bins[1:]):
        lo = int(low * n)
        hi = max(lo + 1, int(high * n))
        indices = order[lo:hi]
        bin_metrics.append({
            "teacher_norm_quantile": [low, high],
            "rows": len(indices),
            "residual_energy": float(residual_norm[indices].square().sum()),
            "mean_relative_row_error": float((residual_norm[indices] / teacher_norm[indices].clamp_min(1e-12)).mean()),
        })
    effective_rank = total_spectrum_energy**2 / max(float(energy.square().sum()), 1e-30)
    result = {
        "rows": n,
        "residual_energy": residual_energy,
        "teacher_energy": teacher_energy,
        "residual_teacher_cosine": cross / max((residual_energy * teacher_energy) ** 0.5, 1e-30),
        "spectrum_energy_estimate": total_spectrum_energy,
        "spectrum_relative_l2_correction": (total_spectrum_energy / max(residual_energy, 1e-30)) ** 0.5,
        "effective_rank": effective_rank,
        "singular_values_top_32": [float(x) for x in singular[:32]],
        "captured_energy": captured,
        "energy_by_teacher_norm_quantile": bin_metrics,
    }
    if basis_vh is not None:
        result["train_basis_captured_energy"] = {
            str(rank): float(projected_energy if rank == len(basis_vh) else 0.0)
        }
    return result, vh


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--root", default="/workspace")
    parser.add_argument("--data-root", default="research/m22c_energy_aware/results/m22h/regenerated/layers/layer_42/real_coding_v1")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--oversample", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not args.execute:
        raise SystemExit("Pass --execute.")
    root = Path(args.root)
    device = torch.device(args.device)
    data = root / args.data_root
    train = torch.load(data / "train.pt", map_location="cpu", weights_only=True).float()
    validation = torch.load(data / "validation.pt", map_location="cpu", weights_only=True).float()
    manifest = json.loads((root / "models/littlebit_compact_v1/layer_42/manifest.json").read_text())
    scales = {
        "gate": manifest["gate_scales"],
        "up": manifest["up_scales"],
    }
    output = {"schema": "m22n_streaming_residual_spectrum_v1", "layer": 42, "branches": {}}
    for branch in ("gate", "up"):
        teacher = load_teacher(root, branch, device)
        student = load_student(root, branch, device)
        omega = torch.randn(INTERMEDIATE, 1024 + args.oversample, device=device, dtype=torch.float32)
        train_result, train_vh = spectrum(
            train, teacher, student, scales[branch], device, omega, args.batch_size
        )
        val_result, _ = spectrum(
            validation, teacher, student, scales[branch], device, omega, args.batch_size
        )
        output["branches"][branch] = {
            "activation_scales": scales[branch],
            "train": train_result,
            "validation": val_result,
            "train_spectrum_basis_validation_projection": {
                "note": "Right singular vectors retained in-process; cross-split projection is reported by the follow-up fitting tool."
            },
        }
        del teacher, student, omega, train_vh
        torch.cuda.empty_cache()
    out = root / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2) + "\n")
    print(out)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
