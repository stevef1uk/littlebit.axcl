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



from torch import nn


class CompressedMLP(nn.Module):

    def __init__(self, layer=1, run="v1"):

        super().__init__()

        base = Path(
            f"training/checkpoints/layer_{layer:02d}"
        )

        evaluation = Path(
            f"training/evaluation/layer_{layer:02d}"
        )

        calibration = json.loads(
            (
                evaluation
                / f"swiglu_joint_{run}"
                / "residual_fp32_v1.json"
            ).read_text()
        )

        assert calibration["layer"] == layer
        assert calibration["weight_gain"] == GAIN

        config = calibration[
            "configurations"
        ]["residual_V_2_1"]

        self.passes = tuple(config["passes"])

        assert self.passes == (2, 1)

        self.gs = config["gate_scales"]
        self.us = config["up_scales"]

        joint = torch.load(
            base / f"swiglu_joint_{run}/best.pt",
            map_location="cpu",
            weights_only=True
        )

        assert joint["step"] == calibration["joint_step"]

        self.joint_step = joint["step"]

        self.gate = JointProjection(
            layer, "gate", joint["branches"]["gate"]
        )

        self.up = JointProjection(
            layer, "up", joint["branches"]["up"]
        )

        del joint

        down = torch.load(
            base / "down_proj_dense_v1/best.pt",
            map_location="cpu",
            weights_only=True
        )

        assert down["projection"] == (
            f"model.layers.{layer}.mlp.down_proj.weight"
        )

        self.down_step = down["step"]

        weight = down["student"]["weight"].to(
            DEVICE
        ).float()

        del down

        self.register_buffer(
            "down_weight",
            grouped_quantize(weight, 4, 32)
        )

        print(
            "Compressed MLP loaded:",
            layer,
            "joint step:", self.joint_step,
            "down step:", self.down_step
        )

    def student_hidden(self, x):

        x = x.float()

        gate = simulate(
            self.gate, x, self.gs, self.passes
        )

        up = simulate(
            self.up, x, self.us, self.passes
        )

        return F.silu(gate) * up

    def forward_fp32(self, x):

        hidden = self.student_hidden(x)

        return hidden @ self.down_weight.T

    def forward(self, x):

        return self.forward_fp32(x).to(x.dtype)
