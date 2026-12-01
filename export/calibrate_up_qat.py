import json
import time
from pathlib import Path

import numpy as np
import torch

DEVICE = "cuda"

torch.backends.cuda.matmul.allow_tf32 = False

ROOT = Path("models/up_qat_v1")

data = np.load(
    ROOT / "up_proj_14b_packed.npz"
)

def unpack(name):
    p = torch.from_numpy(
        data[name + "_packed"]
    ).to(DEVICE, torch.int32)

    rows, cols = map(
        int, data[name + "_shape"]
    )

    shifts = torch.arange(
        32, device=DEVICE, dtype=torch.int32
    )

    bits = ((p.unsqueeze(-1) >> shifts) & 1)
    bits = bits.reshape(rows, -1)[:, :cols]

    return 1.0 - 2.0 * bits.float()

def scale(name):
    return torch.from_numpy(
        data[name]
    ).to(DEVICE, torch.float32)

U = unpack("U")
V = unpack("V")

v1 = scale("v1")
v2 = scale("v2")
u1 = scale("u1")
u2 = scale("u2")

rank_scale = v1 * u2

dataset = torch.load(
    "training/activations/real_coding_v1/train.pt",
    weights_only=True
)

rng = torch.Generator().manual_seed(2031)

indices = torch.randperm(
    len(dataset), generator=rng
)[:1024]

x = dataset[indices].to(DEVICE)

# Separate calibration search and verification samples.
x_search = x[:512]
x_verify = x[512:]

def qdq(t, s, lo=-128, hi=127):
    return (
        torch.round(t / s)
        .clamp(lo, hi) * s
    )

# The existing NPU graph stores binary signs as
# INT8 +/-127 with a weight scale of 2/255.
weight_gain = 127.0 * (2.0 / 255.0)

@torch.inference_mode()
def reference(x):
    h = (x * v2) @ V.T
    z = (h * rank_scale) @ U.T
    return z * u1

@torch.inference_mode()
def simulate(x, scales):

    vi, vo, ui, uo = scales

    h = qdq(x * v2, vi) @ V.T
    h = qdq(h * weight_gain, vo)

    z = qdq(h * rank_scale, ui) @ U.T
    z = qdq(z * weight_gain, uo)

    return z * u1

def error(pred, target):
    return (
        (pred - target).norm()
        / target.norm().clamp_min(1e-12)
    ).item()

target = reference(x_search)

# Initial scales derived from measured P99.99 ranges.
# Derive initial scales from up-projection
# training activations only.

with torch.inference_mode():

    vi_ref = x_search * v2
    vo_ref = vi_ref @ V.T

    ui_ref = vo_ref * rank_scale
    uo_ref = ui_ref @ U.T

    def initial_scale(t):
        return max(
            torch.quantile(
                t.abs().flatten(), 0.9999
            ).item() / 127.0,
            1e-8
        )

    scales = [
        initial_scale(vi_ref),
        initial_scale(vo_ref * weight_gain),
        initial_scale(ui_ref),
        initial_scale(uo_ref * weight_gain)
    ]

    del vi_ref, vo_ref, ui_ref, uo_ref

print("Measured initial scales:", scales)


names = [
    "V_input",
    "V_output",
    "U_input",
    "U_output"
]

multipliers = [
    0.4, 0.55, 0.7, 0.85,
    1.0, 1.15, 1.3, 1.5,
    1.75, 2.0, 2.5
]

start = time.perf_counter()

initial_error = error(
    simulate(x_search, scales),
    target
)

print("Initial scales:", scales)
print("Initial error:", initial_error)

# Coordinate search over all four scales.
for sweep in range(3):

    print(f"\n=== SWEEP {sweep + 1} ===")

    for i, name in enumerate(names):

        base = scales[i]
        best_scale = base

        best_error = error(
            simulate(x_search, scales),
            target
        )

        for multiplier in multipliers:

            candidate = scales.copy()
            candidate[i] = base * multiplier

            e = error(
                simulate(x_search, candidate),
                target
            )

            if e < best_error:
                best_error = e
                best_scale = candidate[i]

        scales[i] = best_scale

        print(
            name,
            "scale:", best_scale,
            "error:", best_error,
            flush=True
        )

search_error = error(
    simulate(x_search, scales),
    target
)

verify_target = reference(x_verify)
verify_pred = simulate(x_verify, scales)

verify_error = error(
    verify_pred,
    verify_target
)

cosine = torch.nn.functional.cosine_similarity(
    verify_pred,
    verify_target,
    dim=-1
).mean().item()

result = {
    "scales": dict(zip(names, scales)),
    "weight_gain": weight_gain,
    "initial_error": initial_error,
    "search_error": search_error,
    "verification_error": verify_error,
    "verification_mean_cosine": cosine,
    "search_samples": len(x_search),
    "verification_samples": len(x_verify),
    "elapsed_seconds": time.perf_counter() - start
}

(ROOT / "calibration_results.json").write_text(
    json.dumps(result, indent=2)
)

print("\n=== OPTIMIZED CALIBRATION ===")
print(json.dumps(result, indent=2))

print("\nREAL QAT CALIBRATION SEARCH COMPLETE")
