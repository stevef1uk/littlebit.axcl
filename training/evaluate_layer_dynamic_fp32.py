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
    f"swiglu_joint_{args.run}/dynamic_fp32_v1.json"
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
    elif passes[0] == 0:
        vi = dynamic_qdq(vi, scales[0])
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


def calibrate(gate, up, x, passes):

    gs = gate.initial_scales(x)
    us = up.initial_scales(x)

    reference = (
        F.silu(gate.reference(x))
        * up.reference(x)
    )

    ref_norm = reference.norm()

    def objective(g, u):

        h = F.silu(g) * u

        return (
            (h-reference).norm() / ref_norm
        ).item()

    g_current = simulate(gate, x, gs, passes)
    u_current = simulate(up, x, us, passes)

    best = objective(g_current, u_current)
    initial = best

    history = []

    for sweep in range(SWEEPS):

        previous = best

        for branch, model, scales in (
            ("gate", gate, gs),
            ("up", up, us)
        ):

            for i in range(2):

                # Dynamic residual quantisation
                # is effectively scale invariant.
                if passes[i] in (0, 2):
                    continue

                base = scales[i]
                best_scale = base

                for multiplier in MULTIPLIERS:

                    trial = scales.copy()
                    trial[i] = base * multiplier

                    candidate = simulate(
                        model, x, trial, passes
                    )

                    if branch == "gate":
                        error = objective(
                            candidate, u_current
                        )
                    else:
                        error = objective(
                            g_current, candidate
                        )

                    if error < best:

                        best = error
                        best_scale = trial[i]

                        if branch == "gate":
                            g_current = candidate
                        else:
                            u_current = candidate

                scales[i] = best_scale

        history.append({
            "sweep": sweep + 1,
            "error": best,
            "gate_scales": gs.copy(),
            "up_scales": us.copy()
        })

        print(
            f"  Sweep {sweep+1}: "
            f"error={best:.6f}",
            flush=True
        )

        if previous - best < 1e-5:
            break

    return {
        "gate_scales": gs,
        "up_scales": us,
        "initial_search_error": initial,
        "optimized_search_error": best,
        "history": history
    }


joint = torch.load(
    BASE / f"swiglu_joint_{args.run}/best.pt",
    map_location="cpu",
    weights_only=True
)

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

train = torch.load(
    DATA / "train.pt",
    map_location="cpu",
    weights_only=True
)

assert train.shape == (32768, 5120)

rng = torch.Generator().manual_seed(SEED)

indices = torch.randperm(
    len(train), generator=rng
)

x_search = train[
    indices[:SEARCH_SAMPLES]
].to(DEVICE)

x_verify = train[
    indices[SEARCH_SAMPLES:2*SEARCH_SAMPLES]
].to(DEVICE)

del train

configs = {
    "static_1_1": (1, 1),
    "residual_V_2_1": (2, 1),
    "dynamic_V_1_1": (0, 1)
}

result = {
    "layer": L,
    "joint_step": joint_step,
    "seed": SEED,
    "search_samples": SEARCH_SAMPLES,
    "weight_gain": GAIN,
    "configurations": {},
    "splits": {}
}

start = time.perf_counter()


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
            "relative_error": (
                self.error / max(self.energy, 1e-30)
            ) ** 0.5,
            "mean_cosine": self.cosine / self.count,
            "mean_token_error": t.mean().item(),
            "median_token_error": t.median().item(),
            "p95_token_error":
                torch.quantile(t, 0.95).item(),
            "p99_token_error":
                torch.quantile(t, 0.99).item(),
            "worst_token_error": t.max().item()
        }


def evaluate(x):

    variants = ["ideal_packed"] + list(configs)

    names = (
        "swiglu_vs_teacher",
        "mlp_vs_teacher",
        "swiglu_vs_packed",
        "mlp_vs_packed"
    )

    accum = {
        variant: {
            name: Accumulator()
            for name in names
        }
        for variant in variants
    }

    for xb in x.split(BATCH):

        xb = xb.to(DEVICE)

        gt = xb @ WG.T
        ut = xb @ WU.T

        ht = F.silu(gt) * ut
        yt = ht @ WD.T

        hp = (
            F.silu(gate.reference(xb))
            * up.reference(xb)
        )

        yp = hp @ WD.T

        for variant in variants:

            if variant == "ideal_packed":

                h = hp
                y = yp

            else:

                c = result["configurations"][variant]

                g = simulate(
                    gate, xb,
                    c["gate_scales"],
                    configs[variant]
                )

                u = simulate(
                    up, xb,
                    c["up_scales"],
                    configs[variant]
                )

                h = F.silu(g) * u
                y = h @ WD.T

            for name, pred, ref in (
                ("swiglu_vs_teacher", h, ht),
                ("mlp_vs_teacher", y, yt),
                ("swiglu_vs_packed", h, hp),
                ("mlp_vs_packed", y, yp)
            ):

                accum[variant][name].add(
                    pred, ref
                )

    return {
        variant: {
            name: metric.result()
            for name, metric in values.items()
        }
        for variant, values in accum.items()
    }


with torch.inference_mode():

    for name, passes in configs.items():

        print(
            f"\n=== CALIBRATING {name} ===",
            flush=True
        )

        c = calibrate(
            gate, up, x_search, passes
        )

        c["passes"] = [max(1, p) for p in passes]
        c["dynamic_V"] = passes[0] in (0, 2)

        c["relative_matmul_workload"] = (
            max(1, passes[0]) * 5120
            + passes[1] * 13824
        ) / (5120 + 13824)

        result["configurations"][name] = c

    print("\n=== TRAIN VERIFICATION ===")

    result["splits"]["train_verification"] = (
        evaluate(x_verify)
    )

    print("\n=== VALIDATION ===")

    x_val = torch.load(
        DATA / "validation.pt",
        map_location="cpu",
        weights_only=True
    )

    assert x_val.shape == (4096, 5120)
    assert torch.isfinite(x_val).all()

    result["splits"]["validation"] = (
        evaluate(x_val)
    )

torch.cuda.synchronize()

result["elapsed_seconds"] = (
    time.perf_counter() - start
)

result["peak_vram_mib"] = (
    torch.cuda.max_memory_allocated() / 2**20
)

with OUT.open("x") as f:
    json.dump(result, f, indent=2)

print("\n=== VALIDATION SUMMARY ===")

for name, values in (
    result["splits"]["validation"].items()
):

    print(
        f"{name:20s} "
        f"SwiGLU_teacher="
        f"{values['swiglu_vs_teacher']['relative_error']:.6f} "
        f"MLP_teacher="
        f"{values['mlp_vs_teacher']['relative_error']:.6f} "
        f"SwiGLU_packed="
        f"{values['swiglu_vs_packed']['relative_error']:.6f} "
        f"MLP_packed="
        f"{values['mlp_vs_packed']['relative_error']:.6f} "
        f"MLP_cosine="
        f"{values['mlp_vs_teacher']['mean_cosine']:.6f}"
    )

print("\nElapsed seconds:", result["elapsed_seconds"])
print("Peak VRAM MiB:", result["peak_vram_mib"])
print("Saved:", OUT)
print("DYNAMIC FP32 EVALUATION COMPLETE")
