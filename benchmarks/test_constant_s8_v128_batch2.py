#!/usr/bin/env python3
"""Physical two-row shared-V traversal test."""

import json
import time
from pathlib import Path

import axengine as axe
import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "objective_l_constant_s8_v128_batch2.axmodel"
WEIGHTS = ROOT / "weights.npz"
SI = np.float32(0.031711131279468536)
SW = np.float32(1.0 / 127.0)
SO = np.float32(2.285839557647705)
ZP = np.int32(132)


def main() -> None:
    packed = np.load(WEIGHTS)["gate_V_packed"][:128]
    bits = np.unpackbits(
        packed.astype("<u4").view(np.uint8),
        bitorder="little",
    ).reshape(128, 5120)
    weight = (1 - 2 * bits.astype(np.int8)).T
    x = np.random.default_rng(20261202).standard_normal(
        (2, 5120), dtype=np.float32
    )
    qx = np.rint(x / SI).clip(-128, 127).astype(np.int32)
    acc = qx @ weight.astype(np.int32)
    qy = np.rint(acc * SI * SW / SO)
    expected = (qy + ZP).clip(0, 255).astype(np.uint8)
    expected = (expected.astype(np.float32) - ZP) * SO
    session = axe.InferenceSession(
        str(MODEL),
        providers=["AXCLRTExecutionProvider"],
    )
    feed = {session.get_inputs()[0].name: x}
    actual = session.run(None, feed)[0].copy()
    for _ in range(10):
        session.run(None, feed)
    timings = []
    for _ in range(100):
        start = time.perf_counter()
        session.run(None, feed)
        timings.append((time.perf_counter() - start) * 1000)
    timings = np.asarray(timings)
    error = actual.astype(np.float64) - expected.astype(np.float64)
    result = {
        "model": MODEL.name,
        "model_bytes": MODEL.stat().st_size,
        "batch": 2,
        "mean_ms": float(timings.mean()),
        "p95_ms": float(np.percentile(timings, 95)),
        "per_row_mean_ms": float(timings.mean() / 2),
        "h2d_bytes_per_run": int(x.nbytes),
        "d2h_bytes_per_run": int(actual.nbytes),
        "max_abs_error": float(np.max(np.abs(error))),
        "relative_l2": float(np.linalg.norm(error) / np.linalg.norm(expected)),
        "cosine": float(
            np.dot(actual.ravel(), expected.ravel())
            / (np.linalg.norm(actual) * np.linalg.norm(expected))
        ),
    }
    output = ROOT / "objective_l14_constant_s8_v128_batch2_physical.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
