#!/usr/bin/env python3
"""Validate the layer-one-calibrated full constant-S8 V graph."""

import json
import time
from pathlib import Path

import axengine as axe
import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "objective_l_constant_s8_v_full_layer1.axmodel"
WEIGHTS = ROOT / "weights.npz"
REFERENCE = ROOT / "layer01_reference.npz"
BASE_SCALE = np.float32(0.09636519274373692)
GAIN = np.float32(127.0 * 0.007843137718737125)
OUTPUT_SCALE = np.float32(1.0)
OUTPUT_ZERO_POINT = np.float32(128.0)


def codes_for_passes(x, v2):
    remaining = x * v2
    result = []
    for _ in range(2):
        positive = np.maximum(np.max(remaining, axis=-1, keepdims=True), 0.0)
        negative = np.maximum(np.max(-remaining, axis=-1, keepdims=True), 0.0)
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
        remaining = remaining - codes * BASE_SCALE * multiplier
    return result


def main() -> None:
    arrays = np.load(WEIGHTS)
    references = np.load(REFERENCE)
    packed = arrays["gate_V_packed"]
    bits = np.unpackbits(
        packed.astype("<u4").view(np.uint8),
        bitorder="little",
    ).reshape(3712, 5120)
    weight = (1 - 2 * bits.astype(np.int32)).astype(np.int32)
    rows = []
    x_all = references["input"]
    v2 = arrays["gate_v2"]
    session = axe.InferenceSession(
        str(MODEL),
        providers=["AXCLRTExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    timings = []
    for x in x_all:
        for codes, effective_scale in codes_for_passes(x[None, :], v2):
            expected = (codes.astype(np.int32) @ weight.T).astype(np.float32)
            expected *= effective_scale * GAIN
            start = time.perf_counter()
            raw = session.run(
                None,
                {input_name: codes.astype(np.float32)},
            )[0].copy()
            timings.append((time.perf_counter() - start) * 1000)
            actual = (
                raw
                * effective_scale
                * GAIN
                / (OUTPUT_SCALE * np.float32(1.0 / 127.0))
            )
            error = actual.astype(np.float64) - expected.astype(np.float64)
            rows.append({
                "relative_l2": float(
                    np.linalg.norm(error) / np.linalg.norm(expected)
                ),
                "cosine": float(
                    np.dot(actual.ravel(), expected.ravel())
                    / (np.linalg.norm(actual) * np.linalg.norm(expected))
                ),
                "max_abs_error": float(np.max(np.abs(error))),
            })
    result = {
        "model": MODEL.name,
        "rows": len(rows),
        "passes": 2,
        "mean_ms": float(np.mean(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
        "mean_relative_l2": float(np.mean([r["relative_l2"] for r in rows])),
        "p95_relative_l2": float(np.percentile(
            [r["relative_l2"] for r in rows], 95
        )),
        "max_relative_l2": float(max(r["relative_l2"] for r in rows)),
        "mean_cosine": float(np.mean([r["cosine"] for r in rows])),
        "min_cosine": float(min(r["cosine"] for r in rows)),
        "max_abs_error": float(max(r["max_abs_error"] for r in rows)),
    }
    output = ROOT / "objective_l16_constant_s8_v_full_layer1.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
