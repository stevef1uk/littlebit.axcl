#!/usr/bin/env python3
"""Measure and validate batch-two constant-packed full-width V."""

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
    remaining = refs["input"][:2] * arrays["gate_v2"]
    codes = []
    scales = []
    for _ in range(2):
        current, scale = dynamic_codes(remaining)
        codes.append(current)
        scales.append(scale)
        remaining -= current * scale
    expected = np.zeros((2, 3712), dtype=np.float32)
    remaining = refs["input"][:2] * arrays["gate_v2"]
    for _ in range(2):
        current, scale = dynamic_codes(remaining)
        expected += (current.astype(np.int32) @ signs.T).astype(np.float32) * scale * GAIN
        remaining -= current * scale
    session = axe.InferenceSession(
        str(MODEL), providers=["AXCLRTExecutionProvider"]
    )
    name = session.get_inputs()[0].name
    feeds = [{name: code.astype(np.float32)} for code in codes]
    for _ in range(5):
        for feed in feeds:
            session.run(None, feed)
    timings = []
    for _ in range(30):
        start = time.perf_counter()
        actual = (
            session.run(None, feeds[0])[0].reshape(2, 3712)
            * scales[0]
            * GAIN
            / np.float32(1.0 / 127.0)
            + session.run(None, feeds[1])[0].reshape(2, 3712)
            * scales[1]
            * GAIN
            / np.float32(1.0 / 127.0)
        )
        timings.append((time.perf_counter() - start) * 1000)
    error = actual.astype(np.float64) - expected.astype(np.float64)
    result = {
        "model": MODEL.name,
        "rows": 2,
        "mean_ms": float(np.mean(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
        "per_row_mean_ms": float(np.mean(timings) / 2.0),
        "h2d_bytes_per_run": int(codes[0].nbytes + codes[1].nbytes),
        "d2h_bytes_per_run": int(actual.nbytes),
        "relative_l2": float(np.linalg.norm(error) / np.linalg.norm(expected)),
        "cosine": float(
            np.dot(actual.ravel(), expected.ravel())
            / (np.linalg.norm(actual) * np.linalg.norm(expected))
        ),
    }
    output = ROOT / "objective_l25_constant_packed_v_full_layer1_batch2.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
