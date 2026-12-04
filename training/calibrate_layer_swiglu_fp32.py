import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from swiglu_fp32_simulator import (
    Projection,
    load_teacher_weight,
    metrics,
    DEVICE,
    GAIN,
    NAMES
)


parser = argparse.ArgumentParser()

parser.add_argument(
    "--layer", type=int, required=True
)

args = parser.parse_args()

LAYER = args.layer

SEED = 2032
SEARCH_SAMPLES = 1024
VERIFY_SAMPLES = 1024
SWEEPS = 5

MULTIPLIERS = [
    0.25, 0.35, 0.5, 0.7,
    0.85, 0.95, 1.0, 1.05,
    1.15, 1.3, 1.5, 2.0
]

DATA = Path(
    f"training/activations/layer_{LAYER:02d}/"
    "real_coding_v1"
)

OUT = Path(
    f"models/layer_{LAYER:02d}/swiglu_fp32_v1"
)

if OUT.exists():
    raise RuntimeError(
        f"Output directory already exists: {OUT}"
    )

gate = Projection(LAYER, "gate")
up = Projection(LAYER, "up")

data = torch.load(
    DATA / "train.pt",
    map_location="cpu",
    weights_only=True
)

assert data.shape == (32768, 5120)

rng = torch.Generator().manual_seed(SEED)

indices = torch.randperm(
    len(data), generator=rng
)

search_indices = indices[:SEARCH_SAMPLES]

verify_indices = indices[
    SEARCH_SAMPLES:
    SEARCH_SAMPLES + VERIFY_SAMPLES
]

x_search = data[search_indices].to(DEVICE)

x_verify = data[verify_indices].to(DEVICE)

del data

history = []

start = time.perf_counter()

with torch.inference_mode():

    gs = gate.initial_scales(x_search)
    us = up.initial_scales(x_search)

    original_gs = gs.copy()
    original_us = us.copy()

    g_ref = gate.reference(x_search)
    u_ref = up.reference(x_search)

    h_ref = F.silu(g_ref) * u_ref

    ref_norm = h_ref.norm()

    def objective(g, u):

        h = F.silu(g) * u

        return (
            (h - h_ref).norm() / ref_norm
        ).item()

    g_current = gate.simulate(x_search, gs)
    u_current = up.simulate(x_search, us)

    initial_error = objective(
        g_current, u_current
    )

    best_error = initial_error

    print("Initial gate scales:", gs)
    print("Initial up scales:", us)
    print("Initial SwiGLU error:", initial_error)

    for sweep in range(SWEEPS):

        previous_error = best_error

        print(f"\n=== SWEEP {sweep + 1} ===")

        for branch, model, scales in (
            ("gate", gate, gs),
            ("up", up, us)
        ):

            for i, name in enumerate(NAMES):

                base = scales[i]
                best_scale = base

                for multiplier in MULTIPLIERS:

                    trial = scales.copy()

                    trial[i] = base * multiplier

                    candidate = model.simulate(
                        x_search, trial
                    )

                    if branch == "gate":

                        error = objective(
                            candidate, u_current
                        )

                    else:

                        error = objective(
                            g_current, candidate
                        )

                    if error < best_error:

                        best_error = error
                        best_scale = trial[i]

                        if branch == "gate":
                            g_current = candidate
                        else:
                            u_current = candidate

                scales[i] = best_scale

                print(
                    branch, name,
                    "scale:", best_scale,
                    "error:", best_error,
                    flush=True
                )

        history.append({
            "sweep": sweep + 1,
            "relative_error": best_error,
            "gate_scales": gs.copy(),
            "up_scales": us.copy()
        })

        if previous_error - best_error < 1e-5:

            print("Converged")
            break

    del g_ref, u_ref, h_ref
    del g_current, u_current, candidate

    print("\n=== VERIFICATION ===")

    gv = gate.reference(x_verify)
    uv = up.reference(x_verify)

    hv = F.silu(gv) * uv

    gb = gate.simulate(
        x_verify, original_gs
    )

    ub = up.simulate(
        x_verify, original_us
    )

    ga, gate_sat = gate.simulate(
        x_verify, gs, True
    )

    ua, up_sat = up.simulate(
        x_verify, us, True
    )

    hq = F.silu(ga) * ua

    WG = load_teacher_weight(
        LAYER, "gate_proj"
    )

    WU = load_teacher_weight(
        LAYER, "up_proj"
    )

    WD = load_teacher_weight(
        LAYER, "down_proj"
    )

    gt = x_verify @ WG.T
    ut = x_verify @ WU.T

    ht = F.silu(gt) * ut

    yt = ht @ WD.T
    yr = hv @ WD.T
    yq = hq @ WD.T

    result = {
        "layer": LAYER,
        "seed": SEED,
        "arithmetic": "S8_input_FP32_output",
        "weight_gain": GAIN,
        "gate_checkpoint_step": gate.step,
        "up_checkpoint_step": up.step,
        "search_samples": SEARCH_SAMPLES,
        "verification_samples": VERIFY_SAMPLES,
        "initial_search_error": initial_error,
        "optimized_search_error": best_error,

        "gate_scales": dict(zip(NAMES, gs)),
        "up_scales": dict(zip(NAMES, us)),

        "verification_before":
            metrics(F.silu(gb) * ub, hv),

        "verification_after":
            metrics(hq, hv),

        "gate_simulated_vs_packed":
            metrics(ga, gv),

        "up_simulated_vs_packed":
            metrics(ua, uv),

        "gate_simulated_vs_teacher":
            metrics(ga, gt),

        "up_simulated_vs_teacher":
            metrics(ua, ut),

        "swiglu_packed_vs_teacher":
            metrics(hv, ht),

        "swiglu_simulated_vs_teacher":
            metrics(hq, ht),

        "mlp_packed_original_down_vs_teacher":
            metrics(yr, yt),

        "mlp_simulated_original_down_vs_teacher":
            metrics(yq, yt),

        "saturation": {
            "gate": gate_sat,
            "up": up_sat
        },

        "history": history,

        "elapsed_seconds":
            time.perf_counter() - start,

        "peak_vram_mib":
            torch.cuda.max_memory_allocated() / 2**20
    }

OUT.mkdir(parents=True, exist_ok=False)

path = OUT / "joint_calibration_results.json"

with path.open("x") as f:

    json.dump(result, f, indent=2)

print(json.dumps(result, indent=2))

print("\nSaved:", path)
print("FP32 JOINT SWIGLU CALIBRATION COMPLETE")
