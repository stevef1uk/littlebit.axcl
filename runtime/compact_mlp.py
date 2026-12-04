"""Compact LittleBit MLP reference inference runtime."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


GAIN = 127.0 * 0.007843137718737125


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def unpack_binary(packed, shape, device):
    packed = torch.from_numpy(
        packed.copy()
    ).to(device=device, dtype=torch.int32)

    shifts = torch.arange(
        32, device=device, dtype=torch.int32
    )

    bits = (packed.unsqueeze(-1) >> shifts) & 1
    bits = bits.reshape(shape[0], -1)
    bits = bits[:, :shape[1]]

    return (1 - 2 * bits).float().contiguous()


def unpack_int4(packed, scales, device):
    packed = torch.from_numpy(
        packed.copy()
    ).to(device)

    scales = torch.from_numpy(
        scales.copy()
    ).to(device).float()

    packed = packed.reshape(5120, 432, 16)

    low = (packed & 15).to(torch.int16)
    high = (packed >> 4).to(torch.int16)

    codes = torch.stack(
        (low, high), dim=-1
    ).reshape(5120, 432, 32)

    codes = torch.where(
        codes >= 8, codes - 16, codes
    )

    assert codes.min().item() >= -7
    assert codes.max().item() <= 7

    return (
        codes.float() * scales.unsqueeze(-1)
    ).reshape(5120, 13824).contiguous()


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
    reconstructed = static_qdq(normalized, scale)

    return reconstructed * multiplier


def residual_qdq(x, scale):
    first = dynamic_qdq(x, scale)
    residual = x - first
    second = dynamic_qdq(residual, scale)
    return first + second


class CompactProjection(nn.Module):

    def __init__(self, arrays, branch, device):
        super().__init__()

        for name, shape in (
            ("U", (13824, 3712)),
            ("V", (3712, 5120))
        ):
            self.register_buffer(
                name,
                unpack_binary(
                    arrays[f"{branch}_{name}_packed"],
                    shape,
                    device
                )
            )

        for name in ("u1", "u2", "v1", "v2"):
            self.register_buffer(
                name,
                torch.from_numpy(
                    arrays[f"{branch}_{name}"].copy()
                ).to(device).float()
            )

        self.register_buffer(
            "rank_scale", self.v1 * self.u2
        )

    def forward(self, x, scales):
        vi = residual_qdq(
            x * self.v2, scales[0]
        )

        vo = (vi @ self.V.T) * GAIN

        ui = static_qdq(
            vo * self.rank_scale, scales[1]
        )

        uo = (ui @ self.U.T) * GAIN

        return uo * self.u1


class CompactMLP(nn.Module):

    def __init__(self, directory, device="cuda"):
        super().__init__()

        directory = Path(directory)

        manifest = json.loads(
            (directory / "manifest.json").read_text()
        )

        assert manifest["format"] == "littlebit_compact_v1"
        assert manifest["hidden_size"] == 5120
        assert manifest["intermediate_size"] == 13824
        assert manifest["rank"] == 3712
        assert manifest["down_group_size"] == 32
        assert manifest["passes"] == [2, 1]
        assert manifest["weight_gain"] == GAIN

        assert manifest["binary_encoding"] == (
            "int32_lsb_first_0_positive"
        )

        assert manifest["down_encoding"] == (
            "signed_int4_even_low_nibble"
        )

        assert manifest["gate_up_scale_dtype"] == "float32"
        assert manifest["down_scale_dtype"] == "float16"

        weights_path = directory / "weights.npz"

        if sha256(weights_path) != manifest["weights_sha256"]:
            raise ValueError("Compact weights SHA256 mismatch")

        self.layer = manifest["layer"]
        self.joint_step = manifest["joint_step"]
        self.down_step = manifest["down_step"]
        self.gs = manifest["gate_scales"]
        self.us = manifest["up_scales"]
        self.passes = tuple(manifest["passes"])

        for scales in (self.gs, self.us):
            assert len(scales) == 2
            assert all(
                math.isfinite(s) and s > 0
                for s in scales
            )

        expected = {}

        for branch in ("gate", "up"):
            for name, shape, dtype in (
                ("U_packed", (13824, 116), "int32"),
                ("V_packed", (3712, 160), "int32"),
                ("u1", (1, 13824), "float32"),
                ("u2", (1, 3712), "float32"),
                ("v1", (1, 3712), "float32"),
                ("v2", (1, 5120), "float32")
            ):
                expected[f"{branch}_{name}"] = (
                    shape, dtype
                )

        expected["down_packed"] = (
            (5120, 6912), "uint8"
        )

        expected["down_scales"] = (
            (5120, 432), "float16"
        )

        with np.load(
            weights_path, allow_pickle=False
        ) as arrays:

            assert set(arrays.files) == set(expected)
            assert set(manifest["arrays"]) == set(expected)

            payload = 0

            for name, (shape, dtype) in expected.items():
                a = arrays[name]

                assert a.shape == shape
                assert str(a.dtype) == dtype
                assert np.isfinite(a).all()

                meta = manifest["arrays"][name]

                assert meta["shape"] == list(shape)
                assert meta["dtype"] == dtype
                assert meta["bytes"] == a.nbytes

                payload += a.nbytes

            assert payload == manifest["payload_bytes"]
            assert payload == 57604096

            assert np.all(arrays["down_scales"] > 0)

            self.gate = CompactProjection(
                arrays, "gate", device
            )

            self.up = CompactProjection(
                arrays, "up", device
            )

            self.register_buffer(
                "down_weight",
                unpack_int4(
                    arrays["down_packed"],
                    arrays["down_scales"],
                    device
                )
            )

        self.manifest = manifest

    def student_hidden(self, x):
        x = x.float()

        gate = self.gate(x, self.gs)
        up = self.up(x, self.us)

        return F.silu(gate) * up

    def forward_fp32(self, x):
        hidden = self.student_hidden(x)
        return hidden @ self.down_weight.T

    def forward(self, x):
        return self.forward_fp32(x).to(x.dtype)
