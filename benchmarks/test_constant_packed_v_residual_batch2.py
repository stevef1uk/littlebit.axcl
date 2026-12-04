#!/usr/bin/env python3
"""Test batching both independently quantized residual V passes."""

import json
import time
from pathlib import Path

import axengine as axe
import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "objective_l_constant_packed_v_full_layer1_batch2_unitlut_fp32.axmodel"
WEIGHTS = ROOT / "weights.npz"
REFERENCE = ROOT / "layer01_reference.npz"
BASE_SCALE = np.float32(0.09636519274373692)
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
    bits = np.unpackbits(
        arrays["gate_V_packed"].astype("<u4").view(np.uint8),
        axis=1,
        bitorder="little",
    ).reshape(3712, 5120)
    signs = (1 - 2 * bits.astype(np.int32)).astype(np.int32)
    remaining = refs["input"][0:1] * arrays["gate_v2"]
    codes = []
    scales = []
    for _ in range(2):
        current, scale = dynamic_codes(remaining)
        codes.append(current[0])
        scales.append(scale[0])
        remaining -= current * scale
    expected = []
    for code, scale in zip(codes, scales):
        expected.append(
            (code.astype(np.int32) @ signs.T).astype(np.float32)
            * scale
            * GAIN
        )
    session = axe.InferenceSession(
        str(MODEL), providers=["AXCLRTExecutionProvider"]
    )
    name = session.get_inputs()[0].name
    feed = {name: np.stack(codes).astype(np.float32)}
    for _ in range(5):
        session.run(None, feed)
    timings = []
    actual = None
    for _ in range(30):
        start = time.perf_counter()
        raw = session.run(None, feed)[0].copy().reshape(2, 3712)
        actual = (
            raw
            * np.asarray(scales).reshape(2, 1)
            * GAIN
            / np.float32(1.0 / 127.0)
        )
        timings.append((time.perf_counter() - start) * 1000)
    expected = np.asarray(expected)
    error = actual.astype(np.float64) - expected.astype(np.float64)
    result = {
        "model": MODEL.name,
        "mean_ms": float(np.mean(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
        "h2d_bytes_per_run": int(feed[name].nbytes),
        "d2h_bytes_per_run": int(actual.nbytes),
        "reconstructed_relative_l2": float(
            np.linalg.norm(np.sum(error, axis=0))
            / np.linalg.norm(np.sum(expected, axis=0))
        ),
        "pass_relative_l2": [
            float(np.linalg.norm(row) / np.linalg.norm(ref))
            for row, ref in zip(error, expected)
        ],
        "note": "One batch call contains both independent residual V passes.",
    }
    output = ROOT / "objective_l31_residual_v_batch2.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
