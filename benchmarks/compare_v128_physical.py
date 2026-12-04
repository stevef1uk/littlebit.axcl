#!/usr/bin/env python3
"""Matched physical comparison of runtime-packed, constant-packed and S8 V128."""

import json
import time
from pathlib import Path

import axengine as axe
import numpy as np


ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights.npz"
MODELS = {
    "A_runtime_packed_binary": ROOT / "gate14b_tile_5120x128.axmodel",
    "B_constant_packed_binary": ROOT / "objective_l_constant_packed_v128.axmodel",
    "C_constant_s8": ROOT / "objective_l_constant_s8_v128.axmodel",
}
INPUT_SCALE = np.float32(0.031711131279468536)
WEIGHT_SCALE = np.float32(1.0 / 127.0)
OUTPUT_SCALE = np.float32(2.285839557647705)
OUTPUT_ZERO_POINT = np.int32(132)


def unpack_weight() -> np.ndarray:
    packed = np.load(WEIGHTS)["gate_V_packed"][:128]
    bits = np.unpackbits(
        packed.astype("<u4").view(np.uint8),
        bitorder="little",
    ).reshape(128, 5120)
    return (1 - 2 * bits.astype(np.int8)).T


def packed_weight() -> np.ndarray:
    packed = np.load(WEIGHTS)["gate_V_packed"][:128]
    return packed.astype("<u4").view(np.uint8).reshape(1, 5, 16384)


def reference(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    qx = np.rint(x / INPUT_SCALE).clip(-128, 127).astype(np.int32)
    acc = qx @ weight.astype(np.int32)
    qy = np.rint(acc * INPUT_SCALE * WEIGHT_SCALE / OUTPUT_SCALE)
    qy = (qy + OUTPUT_ZERO_POINT).clip(0, 255).astype(np.uint8)
    return (qy.astype(np.float32) - OUTPUT_ZERO_POINT) * OUTPUT_SCALE


def close_session(session) -> None:
    inner = getattr(session, "_sess", None)
    if inner is not None and hasattr(inner, "_unload"):
        inner._unload()


def measure(name: str, model: Path, x: np.ndarray, packed: np.ndarray,
            expected: np.ndarray | None) -> tuple[dict, np.ndarray]:
    session = axe.InferenceSession(
        str(model),
        providers=["AXCLRTExecutionProvider"],
    )
    names = {item.name for item in session.get_inputs()}
    feed = {"input": x}
    if "packed" in names:
        feed["packed"] = packed
    actual = session.run(None, feed)[0].copy()
    for _ in range(10):
        session.run(None, feed)
    timings = []
    for _ in range(100):
        start = time.perf_counter()
        session.run(None, feed)
        timings.append((time.perf_counter() - start) * 1000)
    timings = np.asarray(timings)
    error = None if expected is None else (
        actual.astype(np.float64) - expected.astype(np.float64)
    )
    result = {
        "model": model.name,
        "model_bytes": model.stat().st_size,
        "input_names": sorted(names),
        "engine_only_timing_available": False,
        "total_run_min_ms": float(timings.min()),
        "total_run_median_ms": float(np.median(timings)),
        "total_run_mean_ms": float(timings.mean()),
        "total_run_p95_ms": float(np.percentile(timings, 95)),
        "total_run_max_ms": float(timings.max()),
        "h2d_bytes_per_run": int(sum(value.nbytes for value in feed.values())),
        "d2h_bytes_per_run": int(actual.nbytes),
        "max_abs_error": None if error is None else float(np.max(np.abs(error))),
        "relative_l2": None if error is None else float(
            np.linalg.norm(error) / np.linalg.norm(expected)
        ),
        "cosine": None if error is None else float(
            np.dot(actual.ravel(), expected.ravel())
            / (np.linalg.norm(actual) * np.linalg.norm(expected))
        ),
    }
    close_session(session)
    return result, actual


def main() -> None:
    rng = np.random.default_rng(20261202)
    x = rng.standard_normal((1, 5120), dtype=np.float32)
    weight = unpack_weight()
    expected = reference(x, weight)
    packed = packed_weight()
    results = {}
    results["A_runtime_packed_binary"], a_output = measure(
        "A_runtime_packed_binary", MODELS["A_runtime_packed_binary"],
        x, packed, None,
    )
    results["B_constant_packed_binary"], _ = measure(
        "B_constant_packed_binary", MODELS["B_constant_packed_binary"],
        x, packed, a_output,
    )
    results["C_constant_s8"], _ = measure(
        "C_constant_s8", MODELS["C_constant_s8"], x, packed, expected,
    )
    results["comparison"] = {
        "B_vs_A_mean_speedup": (
            results["A_runtime_packed_binary"]["total_run_mean_ms"]
            / results["B_constant_packed_binary"]["total_run_mean_ms"]
        ),
        "C_vs_A_mean_speedup": (
            results["A_runtime_packed_binary"]["total_run_mean_ms"]
            / results["C_constant_s8"]["total_run_mean_ms"]
        ),
    }
    output = ROOT / "objective_l11_l12_v128_physical.json"
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
