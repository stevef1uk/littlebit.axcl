#!/usr/bin/env python3
"""Validate the full constant-packed layer-one V graph."""

import json
import time
from pathlib import Path

import axengine as axe
import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "objective_l_constant_packed_v_full_layer1_unitlut_fp32.axmodel"
WEIGHTS = ROOT / "weights.npz"
REFERENCE = ROOT / "layer01_reference.npz"
BASE_SCALE = np.float32(0.09636519274373692)
GAIN = np.float32(127.0 * 0.007843137718737125)


def passes(x, v2):
    remaining = x * v2
    result = []
    for _ in range(2):
        positive = np.maximum(np.max(remaining, -1, keepdims=True), 0.0)
        negative = np.maximum(np.max(-remaining, -1, keepdims=True), 0.0)
        multiplier = np.maximum(
            np.maximum(
                positive / (127.0 * BASE_SCALE),
                negative / (128.0 * BASE_SCALE),
            ),
            1e-12,
        )
        codes = np.clip(
            np.rint((remaining / multiplier) / BASE_SCALE),
            -128,
            127,
        ).astype(np.int8)
        result.append((codes, multiplier * BASE_SCALE))
        remaining -= codes * BASE_SCALE * multiplier
    return result


def main():
    arrays = np.load(WEIGHTS)
    refs = np.load(REFERENCE)
    bits = np.unpackbits(
        arrays["gate_V_packed"].astype("<u4").view(np.uint8),
        bitorder="little",
    ).reshape(3712, 5120)
    weight = (1 - 2 * bits.astype(np.int32)).astype(np.int32)
    session = axe.InferenceSession(
        str(MODEL), providers=["AXCLRTExecutionProvider"]
    )
    name = session.get_inputs()[0].name
    metrics = []
    timings = []
    for x in refs["input"]:
        for codes, effective_scale in passes(x[None, :], arrays["gate_v2"]):
            expected = codes.astype(np.int32) @ weight.T
            expected = expected.astype(np.float32) * effective_scale * GAIN
            start = time.perf_counter()
            raw = session.run(None, {name: codes.astype(np.float32)})[0].copy()
            timings.append((time.perf_counter() - start) * 1000)
            # This unit-LUT graph uses +/-1 values with the same 1/127
            # MatMul weight scale as the constant-S8 control.
            actual = raw * effective_scale * GAIN / np.float32(1.0 / 127.0)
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
        "rows": 512,
        "mean_ms": float(np.mean(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
        "mean_relative_l2": float(np.mean(metrics[:, 0])),
        "p95_relative_l2": float(np.percentile(metrics[:, 0], 95)),
        "max_relative_l2": float(np.max(metrics[:, 0])),
        "mean_cosine": float(np.mean(metrics[:, 1])),
        "min_cosine": float(np.min(metrics[:, 1])),
        "max_abs_error": float(np.max(metrics[:, 2])),
    }
    output = ROOT / "objective_l23_constant_packed_v_full_layer1_unitlut_fp32.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
