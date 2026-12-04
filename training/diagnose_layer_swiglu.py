import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from swiglu_fp32_simulator import (
    Projection,
    load_teacher_weight,
    DEVICE,
    NAMES
)

parser = argparse.ArgumentParser()
parser.add_argument("--layer", type=int, required=True)
args = parser.parse_args()

L = args.layer

data = Path(
    f"training/activations/layer_{L:02d}/real_coding_v1"
)

out = Path(
    f"training/evaluation/layer_{L:02d}/"
    "swiglu_diagnostics.json"
)

calibration = Path(
    f"models/layer_{L:02d}/swiglu_fp32_v1/"
    "joint_calibration_results.json"
)

if out.exists():
    raise RuntimeError(f"Already exists: {out}")

cal = json.loads(calibration.read_text())

gs = [cal["gate_scales"][n] for n in NAMES]
us = [cal["up_scales"][n] for n in NAMES]

gate = Projection(L, "gate")
up = Projection(L, "up")

WG = load_teacher_weight(L, "gate_proj")
WU = load_teacher_weight(L, "up_proj")
WD = load_teacher_weight(L, "down_proj")

# Reproduce the calibration verification subset.
x = torch.load(
    data / "train.pt",
    map_location="cpu",
    weights_only=True
)

rng = torch.Generator().manual_seed(2032)
indices = torch.randperm(len(x), generator=rng)

x = x[indices[1024:2048]].to(DEVICE)

def error(pred, ref):
    return (
        (pred - ref).norm()
        / ref.norm().clamp_min(1e-12)
    ).item()

def concentration(t):
    energy = t.square().sum(dim=0)
    ordered, idx = energy.sort(descending=True)
    total = energy.sum().clamp_min(1e-12)

    result = {
        "rms": t.square().mean().sqrt().item(),
        "max_abs": t.abs().max().item(),
        "top_channels": idx[:10].tolist()
    }

    for k in (1, 4, 16, 64, 128, 512):
        result[f"top_{k}_energy_fraction"] = (
            ordered[:k].sum() / total
        ).item()

    return result

def channel_error(pred, ref):
    numerator = (pred-ref).square().sum(dim=0)
    denominator = ref.square().sum(dim=0)

    relative = (
        numerator / denominator.clamp_min(1e-12)
    ).sqrt()

    return {
        "median": relative.median().item(),
        "p90": torch.quantile(relative, 0.90).item(),
        "p99": torch.quantile(relative, 0.99).item(),
        "max": relative.max().item()
    }

def input_stats(t, scale):
    q = torch.round(t / scale).clamp(-128, 127)
    reconstructed = q * scale

    return {
        "scale": scale,
        "relative_error": error(reconstructed, t),
        "zero_fraction": (q == 0).float().mean().item(),
        "channel_energy": concentration(t)
    }

with torch.inference_mode():

    gt = x @ WG.T
    ut = x @ WU.T

    gp = gate.reference(x)
    up_p = up.reference(x)

    gq = gate.simulate(x, gs)
    uq = up.simulate(x, us)

    ht = F.silu(gt) * ut
    hp = F.silu(gp) * up_p
    hq = F.silu(gq) * uq

    yt = ht @ WD.T

    variants = {
        "packed_gate_only": F.silu(gp) * ut,
        "packed_up_only": F.silu(gt) * up_p,
        "packed_both": hp,
        "simulated_gate_only": F.silu(gq) * ut,
        "simulated_up_only": F.silu(gt) * uq,
        "simulated_both": hq
    }

    result = {
        "layer": L,
        "tokens": len(x),

        "projection_errors": {
            "gate_packed": error(gp, gt),
            "up_packed": error(up_p, ut),
            "gate_simulated": error(gq, gt),
            "up_simulated": error(uq, ut)
        },

        "energy_concentration": {
            "mlp_input": concentration(x),
            "teacher_gate": concentration(gt),
            "teacher_up": concentration(ut),
            "teacher_swiglu": concentration(ht),
            "packed_gate_error": concentration(gp-gt),
            "packed_up_error": concentration(up_p-ut),
            "packed_swiglu_error": concentration(hp-ht)
        },

        "channel_relative_errors": {
            "gate": channel_error(gp, gt),
            "up": channel_error(up_p, ut),
            "swiglu": channel_error(hp, ht)
        },

        "quantised_inputs": {
            "gate_V": input_stats(x * gate.v2, gs[0]),
            "up_V": input_stats(x * up.v2, us[0])
        },

        "ablation": {}
    }

    for name, h in variants.items():

        result["ablation"][name] = {
            "swiglu_error": error(h, ht),
            "mlp_error": error(h @ WD.T, yt)
        }

out.parent.mkdir(parents=True, exist_ok=True)

with out.open("x") as f:
    json.dump(result, f, indent=2)

print(json.dumps(result, indent=2))
print("\nSaved:", out)
print("SWIGLU DIAGNOSTICS COMPLETE")
