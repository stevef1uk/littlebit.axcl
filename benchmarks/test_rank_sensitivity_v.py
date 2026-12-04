#!/usr/bin/env python3
"""Measure compiled constant-packed V rank controls on the AX8850."""

import json
import re
import subprocess
import time
import argparse
from pathlib import Path

import axengine as axe
import numpy as np


ROOT = Path(__file__).resolve().parent
BASE_SCALE = np.float32(0.09636519274373692)
GAIN = np.float32(127.0 * 0.007843137718737125)
RANKS = (1024, 2048, 3072, 3584)


def cmm_used():
    text = subprocess.run(
        ["/usr/bin/axcl/axcl-smi"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    match = re.search(r"\|\s+(\d+)\s+MiB\s+/\s+7040\s+MiB\s+\|", text)
    return int(match.group(1)) if match else None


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, choices=RANKS)
    args = parser.parse_args()
    arrays = np.load(ROOT / "weights.npz")
    refs = np.load(ROOT / "layer01_reference.npz")
    bits = np.unpackbits(
        arrays["gate_V_packed"].astype("<u4").view(np.uint8),
        bitorder="little",
    ).reshape(3712, 5120)
    signs = (1 - 2 * bits.astype(np.int32)).astype(np.int32)
    rows = refs["input"]
    results = []

    ranks = (args.rank,) if args.rank else RANKS
    for rank in ranks:
        model = ROOT / f"objective_l_rank{rank}_v.axmodel"
        cmm_before = cmm_used()
        session = axe.InferenceSession(
            str(model), providers=["AXCLRTExecutionProvider"]
        )
        cmm_after_load = cmm_used()
        input_name = session.get_inputs()[0].name
        metrics = []
        timings = []
        for x in rows:
            for codes, scale in passes(x[None, :], arrays["gate_v2"]):
                expected = (
                    (codes.astype(np.int32) @ signs[:rank].T).astype(np.float32)
                    * scale
                    * GAIN
                ).reshape(-1)
                for _ in range(2):
                    session.run(None, {input_name: codes.astype(np.float32)})
                start = time.perf_counter()
                raw = session.run(
                    None, {input_name: codes.astype(np.float32)}
                )[0].reshape(-1)
                timings.append((time.perf_counter() - start) * 1000)
                actual = (
                    raw * scale * GAIN / np.float32(1.0 / 127.0)
                ).reshape(-1)
                error = actual.astype(np.float64) - expected.astype(np.float64)
                metrics.append(
                    (
                        np.linalg.norm(error) / np.linalg.norm(expected),
                        np.dot(actual, expected)
                        / (np.linalg.norm(actual) * np.linalg.norm(expected)),
                        np.max(np.abs(error)),
                    )
                )
        metric_array = np.asarray(metrics)
        result = {
            "rank": rank,
            "model": model.name,
            "rows": int(len(metrics)),
            "mean_ms": float(np.mean(timings)),
            "p95_ms": float(np.percentile(timings, 95)),
            "mean_relative_l2": float(np.mean(metric_array[:, 0])),
            "max_relative_l2": float(np.max(metric_array[:, 0])),
            "mean_cosine": float(np.mean(metric_array[:, 1])),
            "max_abs_error": float(np.max(metric_array[:, 2])),
            "cmm_before_mib": cmm_before,
            "cmm_after_load_mib": cmm_after_load,
        }
        results.append(result)
        print(json.dumps(result, sort_keys=True))

    output = ROOT / "objective_l33_rank_sensitivity_v.json"
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
