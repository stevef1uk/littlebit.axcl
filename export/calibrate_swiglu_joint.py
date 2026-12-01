import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DEVICE = "cuda"
SEED = 2032
SEARCH_SAMPLES = 1024
VERIFY_SAMPLES = 1024
SWEEPS = 5

torch.backends.cuda.matmul.allow_tf32 = False

OUT = Path("models/swiglu_joint_v1")
OUT.mkdir(parents=True, exist_ok=True)

GAIN = 127.0 * (2.0 / 255.0)

NAMES = [
    "V_input",
    "V_output",
    "U_input",
    "U_output"
]

MULTIPLIERS = [
    0.5, 0.7, 0.85, 1.0,
    1.15, 1.3, 1.5, 1.75,
    2.0, 2.5, 3.0, 4.0
]

def unpack(packed, shape):
    packed = torch.from_numpy(
        packed.astype(np.int32)
    ).to(DEVICE)

    shifts = torch.arange(
        32, device=DEVICE, dtype=torch.int32
    )

    bits = (
        (packed.unsqueeze(-1) >> shifts) & 1
    )

    bits = bits.reshape(packed.shape[0], -1)
    bits = bits[:, :int(shape[1])]

    return (1 - 2 * bits).float().contiguous()


class Projection:

    def __init__(self, directory, filename):

        directory = Path(directory)

        with np.load(directory / filename) as d:

            self.V = unpack(
                d["V_packed"], d["V_shape"]
            )

            self.U = unpack(
                d["U_packed"], d["U_shape"]
            )

            for name in ("v1", "v2", "u1", "u2"):
                setattr(
                    self,
                    name,
                    torch.from_numpy(
                        d[name].copy()
                    ).to(DEVICE).float()
                )

        self.rank_scale = self.v1 * self.u2

        metadata = json.loads(
            (directory / "calibration_results.json")
            .read_text()
        )

        self.scales = [
            metadata["scales"][name]
            for name in NAMES
        ]

    def reference(self, x):

        h = (x * self.v2) @ self.V.T
        h = h * self.rank_scale

        return (h @ self.U.T) * self.u1

    def simulate(self, x, scales, diagnostics=False):

        saturation = {}

        def qdq(t, scale, name):

            q = torch.round(t / scale)

            if diagnostics:
                saturation[name] = float(
                    ((q < -128) | (q > 127))
                    .float().mean().item()
                )

            return q.clamp(-128, 127) * scale

        vi = qdq(
            x * self.v2,
            scales[0],
            "V_input"
        )

        vo = qdq(
            (vi @ self.V.T) * GAIN,
            scales[1],
            "V_output"
        )

        ui = qdq(
            vo * self.rank_scale,
            scales[2],
            "U_input"
        )

        uo = qdq(
            (ui @ self.U.T) * GAIN,
            scales[3],
            "U_output"
        )

        output = uo * self.u1

        if diagnostics:
            return output, saturation

        return output


def metrics(pred, ref):

    error = pred - ref

    token_error = (
        error.norm(dim=-1)
        / ref.norm(dim=-1).clamp_min(1e-12)
    )

    return {
        "relative_error": float(
            (error.norm() / ref.norm()).item()
        ),
        "mean_token_error": float(
            token_error.mean().item()
        ),
        "median_token_error": float(
            token_error.median().item()
        ),
        "p95_token_error": float(
            torch.quantile(token_error, 0.95).item()
        ),
        "worst_token_error": float(
            token_error.max().item()
        ),
        "mean_cosine": float(
            F.cosine_similarity(
                pred, ref, dim=-1
            ).mean().item()
        ),
        "rms_ratio": float(
            (pred.norm() / ref.norm()).item()
        )
    }


print("Loading trained packed projections")

gate = Projection(
    "models/real_qat_v1",
    "gate_proj_14b_packed.npz"
)

up = Projection(
    "models/up_qat_v1",
    "up_proj_14b_packed.npz"
)

print("Loading training activations")

data = torch.load(
    "training/activations/real_coding_v1/train.pt",
    map_location="cpu",
    weights_only=True
)

assert isinstance(data, torch.Tensor)
assert data.shape == (32768, 5120)

rng = torch.Generator().manual_seed(SEED)

indices = torch.randperm(
    len(data), generator=rng
)

x_search = data[
    indices[:SEARCH_SAMPLES]
].to(DEVICE).float()

x_verify = data[
    indices[
        SEARCH_SAMPLES:
        SEARCH_SAMPLES + VERIFY_SAMPLES
    ]
].to(DEVICE).float()

del data

gs = gate.scales.copy()
us = up.scales.copy()

original_gs = gs.copy()
original_us = us.copy()

history = []

with torch.inference_mode():

    g_ref = gate.reference(x_search)
    u_ref = up.reference(x_search)

    h_ref = F.silu(g_ref) * u_ref

    def objective(g, u):

        h = F.silu(g) * u

        return float(
            ((h - h_ref).norm()
             / h_ref.norm()).item()
        )

    g_current = gate.simulate(x_search, gs)
    u_current = up.simulate(x_search, us)

    initial_error = objective(
        g_current, u_current
    )

    best_error = initial_error

    print("\nInitial gate scales:", gs)
    print("Initial up scales:", us)
    print("Initial SwiGLU error:", initial_error)

    start = time.perf_counter()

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

    elapsed = time.perf_counter() - start

    print("\n=== VERIFICATION ===")

    gv = gate.reference(x_verify)
    uv = up.reference(x_verify)

    hv = F.silu(gv) * uv

    gb, gate_sat_before = gate.simulate(
        x_verify, original_gs, True
    )

    ub, up_sat_before = up.simulate(
        x_verify, original_us, True
    )

    ga, gate_sat_after = gate.simulate(
        x_verify, gs, True
    )

    ua, up_sat_after = up.simulate(
        x_verify, us, True
    )

    before = metrics(F.silu(gb) * ub, hv)
    after = metrics(F.silu(ga) * ua, hv)

    result = {
        "search_samples": SEARCH_SAMPLES,
        "verification_samples": VERIFY_SAMPLES,
        "seed": SEED,
        "weight_gain": GAIN,
        "initial_search_error": initial_error,
        "optimized_search_error": best_error,
        "verification_before": before,
        "verification_after": after,
        "gate_scales": dict(zip(NAMES, gs)),
        "up_scales": dict(zip(NAMES, us)),
        "gate_projection_before": metrics(gb, gv),
        "gate_projection_after": metrics(ga, gv),
        "up_projection_before": metrics(ub, uv),
        "up_projection_after": metrics(ua, uv),
        "saturation_before": {
            "gate": gate_sat_before,
            "up": up_sat_before
        },
        "saturation_after": {
            "gate": gate_sat_after,
            "up": up_sat_after
        },
        "history": history,
        "elapsed_seconds": elapsed,
        "peak_vram_mib":
            torch.cuda.max_memory_allocated()
            / 1024**2
    }

path = OUT / "joint_calibration_results.json"

path.write_text(json.dumps(result, indent=2))

print(json.dumps(result, indent=2))

print("\nSaved:", path)
print("JOINT SWIGLU CALIBRATION COMPLETE")
