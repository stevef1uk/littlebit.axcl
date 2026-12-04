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
    f"training/evaluation/layer_{L:02d}/"
    f"swiglu_joint_{args.run}/complete_mlp_test_v1.json"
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



calibration_path = OUT.parent / "residual_fp32_v1.json"

calibration = json.loads(
    calibration_path.read_text()
)

assert calibration["layer"] == L
assert calibration["weight_gain"] == GAIN

config = calibration[
    "configurations"
]["residual_V_2_1"]

passes = tuple(config["passes"])

assert passes == (2, 1)

gs = config["gate_scales"]
us = config["up_scales"]

joint = torch.load(
    BASE / f"swiglu_joint_{args.run}/best.pt",
    map_location="cpu",
    weights_only=True
)

assert joint["step"] == calibration["joint_step"]

joint_step = joint["step"]

gate = JointProjection(
    L, "gate", joint["branches"]["gate"]
)

up = JointProjection(
    L, "up", joint["branches"]["up"]
)

del joint

down_path = BASE / "down_proj_dense_v1/best.pt"

down = torch.load(
    down_path,
    map_location="cpu",
    weights_only=True
)

assert down["projection"] == (
    f"model.layers.{L}.mlp.down_proj.weight"
)

down_step = down["step"]

WC = down["student"]["weight"].to(
    DEVICE
).float()

del down

WG = load_teacher_weight(L, "gate_proj")
WU = load_teacher_weight(L, "up_proj")
WD = load_teacher_weight(L, "down_proj")

assert WC.shape == WD.shape == (5120, 13824)

start = time.perf_counter()

with torch.inference_mode():

    weights = {
        "original_FP32": WD,
        "compensated_FP32": WC,

        "original_INT4_G32":
            grouped_quantize(WD, 4, 32),

        "compensated_INT4_G128":
            grouped_quantize(WC, 4, 128),

        "compensated_INT4_G32":
            grouped_quantize(WC, 4, 32)
    }


class Accumulator:

    def __init__(self):

        self.error = 0.0
        self.energy = 0.0
        self.cosine = 0.0
        self.count = 0
        self.tokens = []

    def add(self, pred, ref):

        assert torch.isfinite(pred).all()

        diff = pred - ref

        self.error += diff.square().sum().item()
        self.energy += ref.square().sum().item()

        self.cosine += F.cosine_similarity(
            pred, ref, dim=-1
        ).sum().item()

        self.count += len(ref)

        self.tokens.append((
            diff.norm(dim=-1)
            / ref.norm(dim=-1).clamp_min(1e-12)
        ).cpu())

    def result(self):

        t = torch.cat(self.tokens)

        return {
            "relative_error":
                (self.error / self.energy)**0.5,

            "mean_cosine":
                self.cosine / self.count,

            "mean_token_error":
                t.mean().item(),

            "median_token_error":
                t.median().item(),

            "p95_token_error":
                torch.quantile(t, 0.95).item(),

            "p99_token_error":
                torch.quantile(t, 0.99).item(),

            "worst_token_error":
                t.max().item()
        }


def evaluate(split):

    x = torch.load(
        DATA / f"{split}.pt",
        map_location="cpu",
        weights_only=True
    )

    assert x.shape == (4096, 5120)
    assert torch.isfinite(x).all()

    accum = {
        name: Accumulator()
        for name in weights
    }

    accum["ideal_packed"] = Accumulator()

    quant_accum = {
        name: Accumulator()
        for name in (
            "compensated_INT4_G128",
            "compensated_INT4_G32"
        )
    }

    for xb in x.split(BATCH):

        xb = xb.to(DEVICE)

        ht = F.silu(
            xb @ WG.T
        ) * (xb @ WU.T)

        yt = ht @ WD.T

        hp = (
            F.silu(gate.reference(xb))
            * up.reference(xb)
        )

        accum["ideal_packed"].add(
            hp @ WD.T, yt
        )

        hs = F.silu(
            simulate(gate, xb, gs, passes)
        ) * simulate(up, xb, us, passes)

        yc = hs @ WC.T

        for name, weight in weights.items():

            pred = hs @ weight.T

            accum[name].add(pred, yt)

            if name in quant_accum:
                quant_accum[name].add(pred, yc)

    result = {
        name: metric.result()
        for name, metric in accum.items()
    }

    for name, metric in quant_accum.items():

        result[name][
            "quantization_vs_compensated_FP32"
        ] = metric.result()

    print(f"\n=== {split.upper()} SUMMARY ===")

    for name, row in result.items():

        print(
            f"{name:26s} "
            f"error={row['relative_error']:.6f} "
            f"cosine={row['mean_cosine']:.6f} "
            f"p95={row['p95_token_error']:.6f} "
            f"p99={row['p99_token_error']:.6f}"
        )

    return result


results = {
    "layer": L,
    "joint_step": joint_step,
    "down_step": down_step,
    "selected": "compensated_INT4_G32",
    "calibration_source": str(calibration_path),
    "gate_scales": gs,
    "up_scales": us,
    "passes": list(passes),
    "recalibrated": False,
    "down_activation_quantization": False,
    "splits": {}
}

with torch.inference_mode():

    val = evaluate("validation")

    previous = json.loads(
        (
            OUT.parent.parent
            / "down_proj_dense_v1"
            / "quantization_v1.json"
        ).read_text()
    )

    for name, label, fmt in (
        ("original_FP32", "original", "FP32"),
        ("compensated_FP32", "compensated", "FP32"),
        ("original_INT4_G32", "original", "INT4_G32"),
        (
            "compensated_INT4_G128",
            "compensated", "INT4_G128"
        ),
        (
            "compensated_INT4_G32",
            "compensated", "INT4_G32"
        )
    ):

        expected = previous[label][fmt][
            "mlp_vs_teacher"
        ]["relative_error"]

        actual = val[name]["relative_error"]

        delta = abs(actual - expected)

        print(
            f"CHECK {name}: delta={delta:.3e}"
        )

        assert delta < 1e-6, name

    print("COMPLETE MLP VALIDATION REPRODUCTION PASS")

    results["splits"]["validation"] = val

    results["splits"]["test"] = evaluate("test")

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
print("COMPLETE LAYER MLP EVALUATION PASS")
