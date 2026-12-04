#!/usr/bin/env python3
"""CPU-only audit of retained M22J binary checkpoints and histories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[3]


def tensor_stats(tensor: torch.Tensor) -> dict:
    value = tensor.float()
    return {
        "shape": list(value.shape),
        "mean": float(value.mean()),
        "std": float(value.std(unbiased=False)),
        "min": float(value.min()),
        "max": float(value.max()),
        "mean_abs": float(value.abs().mean()),
        "ste_active_fraction": float(((value > -1) & (value < 1)).float().mean()),
        "positive_sign_fraction": float((value >= 0).float().mean()),
    }


def load_cpu(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def audit_branch(
    projection_checkpoint: Path,
    joint_checkpoint: Path,
    history_path: Path,
) -> dict:
    projection = load_cpu(projection_checkpoint)
    joint = load_cpu(joint_checkpoint)
    branch = joint["branches"][
        "gate" if projection_checkpoint.parent.name.endswith("_gate") else "up"
    ]
    projection_latent = projection["latent_parameters"]
    joint_latent = branch["latent_parameters"]

    latent = {}
    sign_changes = {}
    for name in ("U", "V", "u1", "u2", "v1", "v2"):
        current = projection_latent[name].float()
        latent[name] = tensor_stats(current)
        if current.shape == joint_latent[name].shape:
            sign_changes[name] = {
                "fraction": float(
                    (current.sign() != joint_latent[name].float().sign()).float().mean()
                ),
                "count": int(
                    (current.sign() != joint_latent[name].float().sign()).sum()
                ),
            }

    history = json.loads(history_path.read_text())
    rows = history["history"]
    best = min(rows, key=lambda row: row["validation_relative_l2"])
    return {
        "projection_best_step": history["best_step"],
        "projection_best_validation_relative_l2": history[
            "best_validation_relative_l2"
        ],
        "projection_final_step": rows[-1]["step"],
        "projection_final_validation_relative_l2": rows[-1][
            "validation_relative_l2"
        ],
        "latent_at_projection_best": latent,
        "sign_changes_projection_best_to_joint_best": sign_changes,
        "trajectory_limitations": [
            "Retained projection histories contain losses only, not per-step latent tensors.",
            "Retained checkpoints contain no optimizer states or gradients.",
            "Therefore exact sign-flip rates over training and gradient distributions cannot be recovered from these artifacts alone.",
        ],
        "best_history_row": best,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    result = {
        "schema": "m22k_binary_audit_v1",
        "surrogate_gradient": {
            "forward": "sign(x), with zero mapped to +1",
            "backward": "identity gradient for -1 < x < 1; zero outside and at endpoints",
        },
        "constraints": {
            "latent_clipping": False,
            "latent_projection_or_constraint": False,
            "binary_signs_forward": True,
            "learned_scale_parameters": ["u1", "u2", "v1", "v2"],
        },
        "configurations": {},
    }
    for mode in ("historical", "activation_itq", "activation_balance"):
        mode_result = {}
        for projection in ("gate", "up"):
            base = ROOT / "research/m22c_energy_aware/results/m22j"
            mode_result[projection] = audit_branch(
                base / f"layer_42_{mode}_{projection}/best_training.pt",
                base / f"layer_42_{mode}_joint_v4/checkpoint/best.pt",
                base / f"layer_42_{mode}_{projection}/history.json",
            )
        result["configurations"][mode] = mode_result

    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
