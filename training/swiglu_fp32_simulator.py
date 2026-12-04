import math
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open


DEVICE = "cuda"

WEIGHT_SCALE = 0.007843137718737125
GAIN = 127.0 * WEIGHT_SCALE

NAMES = ("V_input", "U_input")

ROOT = Path(
    "checkpoints/Qwen2.5-Coder-14B-Instruct"
)

torch.backends.cuda.matmul.allow_tf32 = False


def load_teacher_weight(layer, projection):

    key = f"model.layers.{layer}.mlp.{projection}.weight"

    index = json.loads(
        (ROOT / "model.safetensors.index.json").read_text()
    )

    with safe_open(
        str(ROOT / index["weight_map"][key]),
        framework="pt",
        device="cpu"
    ) as f:

        return f.get_tensor(key).to(
            DEVICE, dtype=torch.float32
        )


def unpack(packed, shape):

    packed = packed.to(
        DEVICE, dtype=torch.int32
    )

    shape = tuple(int(v) for v in shape)

    shifts = torch.arange(
        32, device=DEVICE, dtype=torch.int32
    )

    bits = (
        (packed.unsqueeze(-1) >> shifts) & 1
    )

    bits = bits.reshape(shape[0], -1)
    bits = bits[:, :shape[1]]

    return (1 - 2 * bits).float().contiguous()


class Projection:

    def __init__(self, layer, branch):

        self.layer = layer
        self.branch = branch

        self.path = Path(
            f"training/checkpoints/layer_{layer:02d}/"
            f"{branch}_proj/best.pt"
        )

        checkpoint = torch.load(
            self.path,
            map_location="cpu",
            weights_only=True
        )

        expected = (
            f"model.layers.{layer}.mlp."
            f"{branch}_proj.weight"
        )

        assert checkpoint["projection"] == expected

        self.step = checkpoint["step"]

        state = checkpoint["student"]

        self.V = unpack(
            state["V_packed"], state["V_shape"]
        )

        self.U = unpack(
            state["U_packed"], state["U_shape"]
        )

        for name in ("v1", "v2", "u1", "u2"):

            setattr(
                self,
                name,
                state[name].to(DEVICE).float()
            )

        self.rank_scale = self.v1 * self.u2

        self.rank = self.V.shape[0]

        assert self.V.shape[1] == 5120
        assert self.U.shape == (13824, self.rank)

        del checkpoint, state

        print(
            f"Loaded layer {layer} {branch}: "
            f"step={self.step}, rank={self.rank}",
            flush=True
        )

    def reference(self, x):

        h = (x * self.v2) @ self.V.T

        h = h * self.rank_scale

        return (h @ self.U.T) * self.u1

    def simulate(self, x, scales, diagnostics=False):

        saturation = {}

        def qdq(t, scale, name):

            assert math.isfinite(scale)
            assert scale > 0

            q = torch.round(t / scale)

            if diagnostics:

                saturation[name] = (
                    ((q < -128) | (q > 127))
                    .float().mean().item()
                )

            return q.clamp(-128, 127) * scale

        vi = qdq(
            x * self.v2,
            scales[0],
            "V_input"
        )

        # FP32 output: no output requantisation.
        vo = (vi @ self.V.T) * GAIN

        ui = qdq(
            vo * self.rank_scale,
            scales[1],
            "U_input"
        )

        # FP32 output: no output requantisation.
        uo = (ui @ self.U.T) * GAIN

        output = uo * self.u1

        if diagnostics:
            return output, saturation

        return output

    def initial_scales(self, x):

        vi = x * self.v2

        sv = max(
            vi.abs().max().item() / 127.0,
            1e-12
        )

        vi_q = (
            torch.round(vi / sv)
            .clamp(-128, 127) * sv
        )

        vo = (vi_q @ self.V.T) * GAIN

        ui = vo * self.rank_scale

        su = max(
            ui.abs().max().item() / 127.0,
            1e-12
        )

        return [sv, su]


def metrics(pred, ref):

    error = pred - ref

    token_error = (
        error.norm(dim=-1)
        / ref.norm(dim=-1).clamp_min(1e-12)
    )

    return {
        "relative_error":
            (error.norm() / ref.norm()).item(),

        "mean_token_error":
            token_error.mean().item(),

        "median_token_error":
            token_error.median().item(),

        "p95_token_error":
            torch.quantile(token_error, 0.95).item(),

        "p99_token_error":
            torch.quantile(token_error, 0.99).item(),

        "worst_token_error":
            token_error.max().item(),

        "mean_cosine":
            F.cosine_similarity(
                pred, ref, dim=-1
            ).mean().item(),

        "rms_ratio":
            (pred.norm() / ref.norm()).item()
    }
