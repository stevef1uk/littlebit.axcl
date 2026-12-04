import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from swiglu_fp32_simulator import (
    Projection,
    unpack,
    load_teacher_weight,
    metrics,
    DEVICE,
    GAIN
)

parser = argparse.ArgumentParser()
parser.add_argument("--layer", type=int, required=True)
parser.add_argument("--run", default="v1")
args = parser.parse_args()

L = args.layer
BATCH = 64
SEED = 2032
SEARCH_SAMPLES = 1024
SWEEPS = 5

MULTIPLIERS = [
    0.25, 0.35, 0.5, 0.7,
    0.85, 0.95, 1.0, 1.05,
    1.15, 1.3, 1.5, 2.0
]

BASE = Path(f"training/checkpoints/layer_{L:02d}")

DATA = Path(
    f"training/activations/layer_{L:02d}/"
    "real_coding_v1"
)

OUT = Path(
    f"training/activations/layer_{L:02d}/"
    "swiglu_residual_fp32_v1"
)

if OUT.exists():
    raise FileExistsError(OUT)

torch.backends.cuda.matmul.allow_tf32 = False


class JointProjection(Projection):

    def __init__(self, layer, branch, checkpoint):

        self.layer = layer
        self.branch = branch
        self.step = checkpoint["step"]

        expected = (
            f"model.layers.{layer}.mlp."
            f"{branch}_proj.weight"
        )

        assert checkpoint["projection"] == expected

        state = checkpoint["student"]

        self.V = unpack(
            state["V_packed"], state["V_shape"]
        )

        self.U = unpack(
            state["U_packed"], state["U_shape"]
        )

        for name in ("v1", "v2", "u1", "u2"):
            setattr(
                self, name,
                state[name].to(DEVICE).float()
            )

        self.rank_scale = self.v1 * self.u2
        self.rank = self.V.shape[0]

        assert self.rank == 3712
        assert self.V.shape == (3712, 5120)
        assert self.U.shape == (13824, 3712)

        print(
            f"Loaded JOINT {branch}: "
            f"step={self.step}, rank={self.rank}",
            flush=True
        )


def static_qdq(x, scale):

    return (
        torch.round(x / scale)
        .clamp(-128, 127) * scale
    )


def dynamic_qdq(x, scale):

    positive = x.amax(
        dim=-1, keepdim=True
    ).clamp_min(0)

    negative = (-x.amin(
        dim=-1, keepdim=True
    )).clamp_min(0)

    multiplier = torch.maximum(
        positive / (127.0 * scale),
        negative / (128.0 * scale)
    ).clamp_min(1e-12)

    normalized = x / multiplier

    reconstructed = static_qdq(
        normalized, scale
    )

    return reconstructed * multiplier


def residual_qdq(x, scale):

    first = dynamic_qdq(x, scale)

    residual = x - first

    second = dynamic_qdq(
        residual, scale
    )

    return first + second


def simulate(model, x, scales, passes):

    vi = x * model.v2

    if passes[0] == 2:
        vi = residual_qdq(vi, scales[0])
    else:
        vi = static_qdq(vi, scales[0])

    vo = (vi @ model.V.T) * GAIN

    ui = vo * model.rank_scale

    if passes[1] == 2:
        ui = residual_qdq(ui, scales[1])
    else:
        ui = static_qdq(ui, scales[1])

    uo = (ui @ model.U.T) * GAIN

    return uo * model.u1


import shutil
import hashlib

BATCH = 64

free_gib = shutil.disk_usage(
    OUT.parent
).free / 2**30

print("Available disk GiB:", free_gib)

if free_gib < 10:
    raise RuntimeError(
        "Insufficient disk headroom"
    )

CALIBRATION = Path(
    f"training/evaluation/layer_{L:02d}/"
    f"swiglu_joint_{args.run}/residual_fp32_v1.json"
)

calibration = json.loads(
    CALIBRATION.read_text()
)

assert calibration["layer"] == L
assert calibration["weight_gain"] == GAIN

selected = "residual_V_2_1"

config = calibration[
    "configurations"
][selected]

passes = tuple(config["passes"])

assert passes == (2, 1)

gs = config["gate_scales"]
us = config["up_scales"]

checkpoint_path = (
    BASE / f"swiglu_joint_{args.run}/best.pt"
)

joint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

assert joint["step"] == calibration["joint_step"]

gate = JointProjection(
    L, "gate", joint["branches"]["gate"]
)

up = JointProjection(
    L, "up", joint["branches"]["up"]
)

joint_step = joint["step"]

del joint

WG = load_teacher_weight(L, "gate_proj")
WU = load_teacher_weight(L, "up_proj")
WD = load_teacher_weight(L, "down_proj")

assert WG.shape == (13824, 5120)
assert WU.shape == (13824, 5120)
assert WD.shape == (5120, 13824)

OUT.mkdir(parents=True, exist_ok=False)

print("\n=== FROZEN ARITHMETIC ===")
print("Joint step:", joint_step)
print("Gate scales:", gs)
print("Up scales:", us)
print("Passes:", passes)
print("Weight gain:", GAIN)


@torch.inference_mode()
def prepare(split, expected_samples):

    print(f"\n=== PREPARING {split.upper()} ===")

    start = time.perf_counter()

    x = torch.load(
        DATA / f"{split}.pt",
        map_location="cpu",
        weights_only=True
    ).float()

    assert x.shape == (
        expected_samples, 5120
    )

    assert torch.isfinite(x).all()

    n = len(x)

    student_hidden = torch.empty(
        (n, 13824), dtype=torch.float32
    )

    teacher_output = torch.empty(
        (n, 5120), dtype=torch.float32
    )

    # Only validation requires teacher hidden
    # activations for the diagnostic control.
    teacher_hidden = (
        torch.empty(
            (n, 13824), dtype=torch.float32
        )
        if split == "validation"
        else None
    )

    hidden_error = 0.0
    hidden_energy = 0.0

    hardware_error = 0.0
    packed_energy = 0.0

    mlp_error = 0.0
    mlp_energy = 0.0

    cosine_sum = 0.0

    for offset in range(0, n, BATCH):

        xb = x[
            offset:offset+BATCH
        ].to(DEVICE)

        # Original teacher.
        gt = xb @ WG.T
        ut = xb @ WU.T

        ht = F.silu(gt) * ut
        yt = ht @ WD.T

        # Ideal packed reference.
        hp = (
            F.silu(gate.reference(xb))
            * up.reference(xb)
        )

        # Frozen residual INT8 simulation.
        gq = simulate(
            gate, xb, gs, passes
        )

        uq = simulate(
            up, xb, us, passes
        )

        hs = F.silu(gq) * uq

        # Original down projection baseline.
        ys = hs @ WD.T

        for t in (ht, hp, hs, yt, ys):
            assert torch.isfinite(t).all()

        end = offset + len(xb)

        student_hidden[offset:end] = hs.cpu()
        teacher_output[offset:end] = yt.cpu()

        if teacher_hidden is not None:
            teacher_hidden[offset:end] = ht.cpu()

        hidden_error += (
            (hs - ht).square().sum().item()
        )

        hidden_energy += ht.square().sum().item()

        hardware_error += (
            (hs - hp).square().sum().item()
        )

        packed_energy += hp.square().sum().item()

        mlp_error += (
            (ys - yt).square().sum().item()
        )

        mlp_energy += yt.square().sum().item()

        cosine_sum += F.cosine_similarity(
            ys, yt, dim=-1
        ).sum().item()

        if end % 4096 == 0 or end == n:

            print(
                f"{split}: {end}/{n}",
                flush=True
            )

    result = {
        "samples": n,

        "swiglu_student_vs_teacher_error":
            (hidden_error / hidden_energy)**0.5,

        "swiglu_simulated_vs_reference_error":
            (hardware_error / packed_energy)**0.5,

        "mlp_error_with_original_down":
            (mlp_error / mlp_energy)**0.5,

        "mlp_cosine_with_original_down":
            cosine_sum / n
    }

    # Verify exact agreement with the previous
    # residual validation experiment before saving.
    if split == "validation":

        expected = calibration[
            "splits"
        ]["validation"][selected]

        comparisons = {
            "swiglu_student_vs_teacher_error":
                expected[
                    "swiglu_vs_teacher"
                ]["relative_error"],

            "swiglu_simulated_vs_reference_error":
                expected[
                    "swiglu_vs_packed"
                ]["relative_error"],

            "mlp_error_with_original_down":
                expected[
                    "mlp_vs_teacher"
                ]["relative_error"],

            "mlp_cosine_with_original_down":
                expected[
                    "mlp_vs_teacher"
                ]["mean_cosine"]
        }

        for name, reference in comparisons.items():

            actual = result[name]
            difference = abs(actual - reference)

            print(
                f"CHECK {name}: "
                f"actual={actual:.9f} "
                f"expected={reference:.9f} "
                f"delta={difference:.3e}"
            )

            assert difference < 1e-6, name

        print("VALIDATION REPRODUCTION PASS")

    payload = {
        "student_hidden": student_hidden,
        "teacher_output": teacher_output
    }

    if teacher_hidden is not None:
        payload["teacher_hidden"] = teacher_hidden

    destination = OUT / f"{split}.pt"
    temporary = OUT / f"{split}.pt.tmp"

    assert not destination.exists()
    assert not temporary.exists()

    torch.save(payload, temporary)
    temporary.rename(destination)

    result["file_mib"] = (
        destination.stat().st_size / 2**20
    )

    result["seconds"] = (
        time.perf_counter() - start
    )

    result["peak_vram_mib"] = (
        torch.cuda.max_memory_allocated() / 2**20
    )

    print(json.dumps(result, indent=2))

    return result


results = {
    "layer": L,
    "joint_run": args.run,
    "joint_step": joint_step,
    "checkpoint": str(checkpoint_path),
    "calibration_source": str(CALIBRATION),

    "calibration_sha256": hashlib.sha256(
        CALIBRATION.read_bytes()
    ).hexdigest(),

    "arithmetic": "S8_residual_V_FP32_output",
    "weight_gain": GAIN,
    "passes": list(passes),
    "gate_scales": gs,
    "up_scales": us,

    "source_activation_dataset": str(DATA),
    "training_teacher_hidden_saved": False,
    "splits": {}
}

# Validate first, before allocating and saving
# the much larger training dataset.
results["splits"]["validation"] = prepare(
    "validation", 4096
)

results["splits"]["train"] = prepare(
    "train", 32768
)

torch.cuda.synchronize()

path = OUT / "preparation_results.json"

with path.open("x") as f:
    json.dump(results, f, indent=2)

print("\n=== PREPARATION RESULTS ===")
print(json.dumps(results, indent=2))

print(
    "Remaining disk GiB:",
    shutil.disk_usage(OUT).free / 2**30
)

print("Saved:", path)
print("LAYER DOWN ACTIVATION PREPARATION COMPLETE")
