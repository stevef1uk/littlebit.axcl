#!/usr/bin/env python3
"""Physical benchmark for the full constant-S8 U control."""

import json
import time
from pathlib import Path

import axengine as axe
import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "objective_l_constant_s8_u_full_layer1.axmodel"
WEIGHTS = ROOT / "weights.npz"
SCALE = np.float32(32.0)
WEIGHT_SCALE = np.float32(1.0 / 127.0)


def main():
    arrays = np.load(WEIGHTS)
    bits = np.unpackbits(
        arrays["gate_U_packed"].astype("<u4").view(np.uint8),
        bitorder="little",
    ).reshape(13824, 3712)
    weight = (1 - 2 * bits.astype(np.int32)).astype(np.int32)
    codes = np.random.default_rng(20261202).integers(
        -128, 128, (1, 3712), dtype=np.int8
    )
    expected = (codes.astype(np.int32) @ weight.T).astype(np.float32)
    expected *= WEIGHT_SCALE
    session = axe.InferenceSession(
        str(MODEL), providers=["AXCLRTExecutionProvider"]
    )
    name = session.get_inputs()[0].name
    actual_raw = session.run(None, {name: codes.astype(np.float32)})[0].copy()
    for _ in range(10):
        session.run(None, {name: codes.astype(np.float32)})
    timings = []
    for _ in range(30):
        start = time.perf_counter()
        session.run(None, {name: codes.astype(np.float32)})
        timings.append((time.perf_counter() - start) * 1000)
    actual = actual_raw
    error = actual.astype(np.float64) - expected.astype(np.float64)
    result = {
        "model": MODEL.name,
        "model_bytes": MODEL.stat().st_size,
        "mean_ms": float(np.mean(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
        "h2d_bytes_per_run": int(codes.nbytes),
        "d2h_bytes_per_run": int(actual.nbytes),
        "relative_l2": float(np.linalg.norm(error) / np.linalg.norm(expected)),
        "cosine": float(
            np.dot(actual.ravel(), expected.ravel())
            / (np.linalg.norm(actual) * np.linalg.norm(expected))
        ),
        "max_abs_error": float(np.max(np.abs(error))),
        "note": "S8 performance control; random normalized U input",
    }
    output = ROOT / "objective_l19_constant_s8_u_full_layer1.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
