#!/usr/bin/env python3
"""Validate the unit-LUT constant-packed full-width layer-one U graph."""

import json
import time
from pathlib import Path

import axengine as axe
import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "objective_l_constant_packed_u_full_layer1_unitlut_fp32.axmodel"
WEIGHTS = ROOT / "weights.npz"
REFERENCE = ROOT / "layer01_reference.npz"
BASE_SCALE = np.float32(0.09636519274373692)
U_SCALE = np.float32(0.004220255498341688)
GAIN = np.float32(127.0 * 0.007843137718737125)


def dynamic_codes(values):
    positive = np.maximum(np.max(values, -1, keepdims=True), 0.0)
    negative = np.maximum(np.max(-values, -1, keepdims=True), 0.0)
    multiplier = np.maximum(
        np.maximum(
            positive / (127.0 * BASE_SCALE),
            negative / (128.0 * BASE_SCALE),
        ),
        1e-12,
    )
    codes = np.clip(
        np.rint((values / multiplier) / BASE_SCALE),
        -128,
        127,
    ).astype(np.int8)
    return codes, multiplier * BASE_SCALE


def main():
    arrays = np.load(WEIGHTS)
    refs = np.load(REFERENCE)
    v_bits = np.unpackbits(
        arrays["gate_V_packed"].astype("<u4").view(np.uint8),
        axis=1,
        bitorder="little",
    ).reshape(3712, 5120)
    u_bits = np.unpackbits(
        arrays["gate_U_packed"].astype("<u4").view(np.uint8),
        axis=1,
        bitorder="little",
    ).reshape(13824, 3712)
    v_weight = (1 - 2 * v_bits.astype(np.int32)).astype(np.int32)
    u_weight = (1 - 2 * u_bits.astype(np.int32)).astype(np.int32)
    rank_scale = arrays["gate_v1"] * arrays["gate_u2"]
    u1 = arrays["gate_u1"]
    session = axe.InferenceSession(
        str(MODEL), providers=["AXCLRTExecutionProvider"]
    )
    name = session.get_inputs()[0].name
    metrics = []
    timings = []
    for x in refs["input"]:
        remaining = x[None, :] * arrays["gate_v2"]
        v_output = np.zeros((1, 3712), dtype=np.float32)
        for _ in range(2):
            codes, effective_scale = dynamic_codes(remaining)
            v_output += (
                (codes.astype(np.int32) @ v_weight.T).astype(np.float32)
                * effective_scale
                * GAIN
            )
            remaining -= codes * effective_scale
        u_codes = np.clip(
            np.rint((v_output * rank_scale) / U_SCALE), -128, 127
        ).astype(np.int8)
        expected = (
            (u_codes.astype(np.int32) @ u_weight.T).astype(np.float32)
            * U_SCALE
            * GAIN
            * u1
        )
        start = time.perf_counter()
        raw = session.run(None, {name: u_codes.astype(np.float32)})[0].copy()
        timings.append((time.perf_counter() - start) * 1000)
        actual = raw * np.float32(127.0) * U_SCALE * GAIN * u1
        error = actual.astype(np.float64) - expected.astype(np.float64)
        metrics.append((
            np.linalg.norm(error) / np.linalg.norm(expected),
            np.dot(actual.ravel(), expected.ravel())
            / (np.linalg.norm(actual) * np.linalg.norm(expected)),
            np.max(np.abs(error)),
        ))
    metrics = np.asarray(metrics)
    result = {
        "model": MODEL.name,
        "rows": len(refs["input"]),
        "mean_ms": float(np.mean(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
        "mean_relative_l2": float(np.mean(metrics[:, 0])),
        "p95_relative_l2": float(np.percentile(metrics[:, 0], 95)),
        "max_relative_l2": float(np.max(metrics[:, 0])),
        "mean_cosine": float(np.mean(metrics[:, 1])),
        "min_cosine": float(np.min(metrics[:, 1])),
        "max_abs_error": float(np.max(metrics[:, 2])),
    }
    output = ROOT / "objective_l23_constant_packed_u_full_layer1_unitlut_fp32.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
