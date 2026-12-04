#!/usr/bin/env python3
"""Physical benchmark for the complete constant-S8 V projection."""

import json
import time
from pathlib import Path

import axengine as axe
import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "objective_l_constant_s8_v_full.axmodel"
WEIGHTS = ROOT / "weights.npz"
INPUT_SCALE = np.float32(0.0044999998062849045)
WEIGHT_SCALE = np.float32(1.0 / 127.0)
OUTPUT_SCALE = np.float32(0.3499999940395355)
OUTPUT_ZERO_POINT = np.int32(128)


def unpack_weight() -> np.ndarray:
    packed = np.load(WEIGHTS)["gate_V_packed"]
    bits = np.unpackbits(
        packed.astype("<u4").view(np.uint8),
        bitorder="little",
    ).reshape(3712, 5120)
    return (1 - 2 * bits.astype(np.int8)).T


def reference(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    qx = np.rint(x / INPUT_SCALE).clip(-128, 127).astype(np.int32)
    acc = qx @ weight.astype(np.int32)
    qy = np.rint(acc * INPUT_SCALE * WEIGHT_SCALE / OUTPUT_SCALE)
    qy = (qy + OUTPUT_ZERO_POINT).clip(0, 255).astype(np.uint8)
    return (qy.astype(np.float32) - OUTPUT_ZERO_POINT) * OUTPUT_SCALE


def main() -> None:
    rng = np.random.default_rng(20261202)
    x = rng.standard_normal((1, 5120), dtype=np.float32)
    weight = unpack_weight()
    expected = reference(x, weight)
    start = time.perf_counter()
    session = axe.InferenceSession(
        str(MODEL),
        providers=["AXCLRTExecutionProvider"],
    )
    load_ms = (time.perf_counter() - start) * 1000
    feed = {session.get_inputs()[0].name: x}
    start = time.perf_counter()
    actual = session.run(None, feed)[0].copy()
    first_ms = (time.perf_counter() - start) * 1000
    for _ in range(10):
        session.run(None, feed)
    timings = []
    for _ in range(30):
        start = time.perf_counter()
        session.run(None, feed)
        timings.append((time.perf_counter() - start) * 1000)
    timings = np.asarray(timings)
    error = actual.astype(np.float64) - expected.astype(np.float64)
    result = {
        "model": MODEL.name,
        "model_bytes": MODEL.stat().st_size,
        "load_ms": load_ms,
        "first_ms": first_ms,
        "mean_ms": float(timings.mean()),
        "median_ms": float(np.median(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
        "max_ms": float(timings.max()),
        "h2d_bytes_per_run": int(x.nbytes),
        "d2h_bytes_per_run": int(actual.nbytes),
        "max_abs_error": float(np.max(np.abs(error))),
        "relative_l2": float(np.linalg.norm(error) / np.linalg.norm(expected)),
        "cosine": float(
            np.dot(actual.ravel(), expected.ravel())
            / (np.linalg.norm(actual) * np.linalg.norm(expected))
        ),
    }
    output = ROOT / "objective_l13_constant_s8_v_full_physical.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
