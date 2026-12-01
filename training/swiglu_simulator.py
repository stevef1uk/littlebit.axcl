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
