import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from swiglu_fp32_simulator import (
    load_teacher_weight,
    DEVICE
)

parser = argparse.ArgumentParser()
parser.add_argument("--layer", type=int, required=True)
args = parser.parse_args()

L = args.layer
BATCH = 64

torch.backends.cuda.matmul.allow_tf32 = False

DATA = Path(
    f"training/activations/layer_{L:02d}/"
    "swiglu_residual_fp32_v1"
)

CKPT = Path(
    f"training/checkpoints/layer_{L:02d}/"
    "down_proj_dense_v1/best.pt"
)

OUT = Path(
    f"training/evaluation/layer_{L:02d}/"
    "down_proj_dense_v1/quantization_v1.json"
)

if OUT.exists():
    raise FileExistsError(OUT)

start = time.perf_counter()

preparation = json.loads(
    (DATA / "preparation_results.json").read_text()
)

assert preparation["layer"] == L
assert preparation["passes"] == [2, 1]

checkpoint = torch.load(
    CKPT,
    map_location="cpu",
    weights_only=True
)

expected_key = (
    f"model.layers.{L}.mlp.down_proj.weight"
)

assert checkpoint["projection"] == expected_key

step = checkpoint["step"]

WC = checkpoint["student"]["weight"].to(
    DEVICE
).float()

del checkpoint

WT = load_teacher_weight(L, "down_proj")

assert WT.shape == WC.shape == (5120, 13824)

print("Layer:", L)
print("Compensated checkpoint step:", step)
print("Weight shape:", tuple(WC.shape))

data = torch.load(
    DATA / "validation.pt",
    map_location="cpu",
    weights_only=True
)

X = data["student_hidden"].to(DEVICE).float()
Y = data["teacher_output"].to(DEVICE).float()
HT = data["teacher_hidden"].to(DEVICE).float()

del data

assert X.shape == HT.shape == (4096, 13824)
assert Y.shape == (4096, 5120)

for tensor in (X, Y, HT, WT, WC):
    assert torch.isfinite(tensor).all()


def grouped_quantize(weight, bits, group_size):

    rows, cols = weight.shape

    assert cols % group_size == 0

    groups = weight.reshape(
        rows, cols // group_size, group_size
    )

    qmax = 2 ** (bits - 1) - 1

    # Symmetric per-group quantisation.
    scale = (
        groups.abs().amax(dim=-1, keepdim=True)
        / qmax
    )

    # Simulate stored FP16 scales.
    scale = scale.clamp_min(
        2**-24
    ).half().float()

    codes = torch.round(
        groups / scale
    ).clamp(-qmax, qmax)

    restored = (
        codes * scale
    ).reshape_as(weight)

    assert torch.isfinite(restored).all()

    return restored


def payload_mib(weight, bits, group_size=None):

    n = weight.numel()

    weight_bytes = n * bits // 8

    scale_bytes = (
        n // group_size * 2
        if group_size is not None
        else 0
    )

    return (
        weight_bytes + scale_bytes
    ) / 2**20


def project(x, weight):

    return torch.cat([
        xb @ weight.T
        for xb in x.split(BATCH)
    ], dim=0)


def metrics(pred, ref):

    diff = pred - ref

    token_error = (
        diff.norm(dim=-1)
        / ref.norm(dim=-1).clamp_min(1e-12)
    )

    return {
        "relative_error": (
            diff.norm()
            / ref.norm().clamp_min(1e-12)
        ).item(),

        "mean_cosine": F.cosine_similarity(
            pred, ref, dim=-1
        ).mean().item(),

        "mean_token_error":
            token_error.mean().item(),

        "median_token_error":
            token_error.median().item(),

        "p95_token_error":
            torch.quantile(token_error, 0.95).item(),

        "p99_token_error":
            torch.quantile(token_error, 0.99).item(),

        "worst_token_error":
            token_error.max().item()
    }


formats = [
    ("FP32", 32, None),
    ("BF16", 16, None),
    ("INT8_G128", 8, 128),
    ("INT4_G256", 4, 256),
    ("INT4_G128", 4, 128),
    ("INT4_G64", 4, 64),
    ("INT4_G32", 4, 32)
]

PACKED_GATE_UP_MIB = 17790976 / 2**20

results = {
    "layer": L,
    "checkpoint": str(CKPT),
    "checkpoint_step": step,
    "activation_dataset": str(DATA),
    "split": "validation",
    "samples": len(X),
    "quantization": (
        "symmetric_grouped_FP16_scales"
    ),
    "activation_arithmetic": (
        "frozen_residual_V_2_1"
    ),
    "gate_up_payload_mib": PACKED_GATE_UP_MIB,
    "original": {},
    "compensated": {}
}

with torch.inference_mode():

    original_baseline = project(X, WT)
    compensated_baseline = project(X, WC)

    original_error = metrics(
        original_baseline, Y
    )["relative_error"]

    compensated_error = metrics(
        compensated_baseline, Y
    )["relative_error"]

    expected = preparation[
        "splits"
    ]["validation"]["mlp_error_with_original_down"]

    print("\n=== BASELINE CHECKS ===")

    print("Original error:", original_error)
    print("Expected original:", expected)

    assert abs(original_error - expected) < 1e-6

    print("Compensated error:", compensated_error)

    history_path = OUT.parent / "history.json"

    history = json.loads(
        history_path.read_text()
    )

    best = next(
        row for row in history
        if row["step"] == step
    )

    expected_compensated = best["relative_error"]

    print(
        "Expected compensated:",
        expected_compensated
    )

    assert abs(
        compensated_error - expected_compensated
    ) < 1e-6

    print("BASELINE REPRODUCTION PASS")

    for label, weight, reference in (
        ("original", WT, original_baseline),
        ("compensated", WC, compensated_baseline)
    ):

        print(f"\n=== {label.upper()} DOWN ===")

        for name, bits, group in formats:

            if name == "FP32":
                WQ = weight

            elif name == "BF16":
                WQ = weight.bfloat16().float()

            else:
                WQ = grouped_quantize(
                    weight, bits, group
                )

            pred = project(X, WQ)
            teacher_input_pred = project(HT, WQ)

            down_mib = payload_mib(
                weight, bits, group
            )

            row = {
                "bits": bits,
                "group_size": group,

                "down_payload_mib": down_mib,

                "complete_mlp_payload_mib":
                    down_mib + PACKED_GATE_UP_MIB,

                "effective_down_bpw":
                    down_mib * 2**20 * 8
                    / weight.numel(),

                "weight_relative_error": (
                    (WQ - weight).norm()
                    / weight.norm()
                ).item(),

                "mlp_vs_teacher":
                    metrics(pred, Y),

                "mlp_vs_unquantized":
                    metrics(pred, reference),

                "teacher_input_vs_teacher":
                    metrics(teacher_input_pred, Y)
            }

            results[label][name] = row

            print(
                f"{name:12s} "
                f"MLP_error="
                f"{row['mlp_vs_teacher']['relative_error']:.6f} "
                f"cosine="
                f"{row['mlp_vs_teacher']['mean_cosine']:.6f} "
                f"quant_error="
                f"{row['mlp_vs_unquantized']['relative_error']:.6f} "
                f"payload={down_mib:.3f} MiB",
                flush=True
            )

            del WQ, pred, teacher_input_pred

print("\n=== COMPENSATION COMPARISON ===")

results["comparison"] = {}

for name, _, _ in formats:

    original = results[
        "original"
    ][name]["mlp_vs_teacher"]["relative_error"]

    compensated = results[
        "compensated"
    ][name]["mlp_vs_teacher"]["relative_error"]

    improvement = (
        1.0 - compensated / original
    ) * 100

    results["comparison"][name] = {
        "original_error": original,
        "compensated_error": compensated,
        "relative_improvement_percent": improvement
    }

    print(
        f"{name:12s} "
        f"original={original:.6f} "
        f"compensated={compensated:.6f} "
        f"improvement={improvement:.2f}%"
    )

torch.cuda.synchronize()

results["elapsed_seconds"] = (
    time.perf_counter() - start
)

results["peak_vram_mib"] = (
    torch.cuda.max_memory_allocated() / 2**20
)

with OUT.open("x") as f:
    json.dump(results, f, indent=2)

print("\nElapsed seconds:", results["elapsed_seconds"])
print("Peak VRAM MiB:", results["peak_vram_mib"])
print("Saved:", OUT)
print("LAYER DOWN QUANTIZATION COMPLETE")
