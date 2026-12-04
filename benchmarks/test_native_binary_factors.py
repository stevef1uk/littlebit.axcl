"""Isolated ARM packed-binary factor feasibility benchmark.

This benchmark does not alter the production graph runtime and never expands
packed factors into a dense floating-point matrix.
"""

import argparse
import json
import resource
import subprocess
import time
from pathlib import Path

import numpy as np

from runtime.binary_factor_int8 import BinaryFactorINT8
from runtime.compact_down_int4 import CompactDownINT4


ROOT = Path(__file__).resolve().parents[1]


def dynamic_codes(values, scale):
    positive = np.maximum(np.max(values, axis=-1, keepdims=True), 0.0)
    negative = np.maximum(np.max(-values, axis=-1, keepdims=True), 0.0)
    multiplier = np.maximum(
        np.maximum(positive / (127.0 * scale), negative / (128.0 * scale)),
        1e-12,
    )
    codes = np.clip(
        np.rint((values / multiplier) / scale), -128, 127
    ).astype(np.int8)
    return codes.reshape(-1), np.full(
        values.shape[-1] // 32, float(multiplier[0, 0] * scale),
        dtype=np.float32,
    )


def static_codes(values, scale):
    return np.clip(np.rint(values / scale), -128, 127).astype(np.int8).reshape(-1)


def silu(values):
    return values / (1.0 + np.exp(-np.clip(values, -80.0, 80.0)))


def metrics(actual, expected):
    difference = actual.astype(np.float64) - expected.astype(np.float64)
    return {
        "relative_l2": float(
            np.linalg.norm(difference) / max(np.linalg.norm(expected), 1e-12)
        ),
        "mean_cosine": float(np.mean(
            np.sum(actual * expected, axis=-1)
            / np.maximum(
                np.linalg.norm(actual, axis=-1) * np.linalg.norm(expected, axis=-1),
                1e-12,
            )
        )),
    }


def temperature():
    try:
        return subprocess.check_output(
            ["vcgencmd", "measure_temp"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(args):
    with np.load(args.weights, allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    manifest = json.loads((args.weights.parent / "manifest.json").read_text())
    with np.load(args.reference, allow_pickle=False) as archive:
        reference = {name: archive[name][:args.rows].copy() for name in (
            "input", "gate", "up", "swiglu_hidden", "compact_mlp_output",
        )}
    threads = args.threads
    factors = {}
    for branch in ("gate", "up"):
        factors[(branch, "V")] = BinaryFactorINT8(
            args.library, arrays[f"{branch}_V_packed"],
            output_scale=127.0 * 0.007843137718737125, threads=threads
        )
        factors[(branch, "U")] = BinaryFactorINT8(
            args.library, arrays[f"{branch}_U_packed"],
            output_scale=127.0 * 0.007843137718737125, threads=threads
        )
    down = CompactDownINT4(
        args.down_library, arrays["down_packed"], arrays["down_scales"], threads
    )
    physical = {name: np.empty_like(reference[name]) for name in (
        "gate", "up", "swiglu_hidden", "compact_mlp_output"
    )}
    timings = []
    v_timings = []
    u_timings = []
    gate_up_timings = []
    down_timings = []
    started = time.perf_counter()
    for row, input_value in enumerate(reference["input"]):
        row_started = time.perf_counter()
        branches = {}
        gate_up_started = time.perf_counter()
        for branch, scales in (
            ("gate", manifest["gate_scales"]),
            ("up", manifest["up_scales"]),
        ):
            v_input = input_value.reshape(1, -1) * arrays[f"{branch}_v2"]
            first, first_scale = dynamic_codes(v_input, scales[0])
            residual = v_input - first.reshape(1, -1) * first_scale[0]
            second, second_scale = dynamic_codes(residual, scales[0])
            v_started = time.perf_counter()
            v = (
                factors[(branch, "V")].matvec(first, first_scale)
                + factors[(branch, "V")].matvec(second, second_scale)
            )
            v_timings.append((time.perf_counter() - v_started) * 1000.0)
            rank_scale = arrays[f"{branch}_v1"] * arrays[f"{branch}_u2"]
            u_codes = static_codes(v * rank_scale, scales[1])
            u_scales = np.full(arrays[f"{branch}_U_packed"].shape[1],
                               scales[1], dtype=np.float32)
            u_started = time.perf_counter()
            branches[branch] = (
                factors[(branch, "U")].matvec(u_codes, u_scales)
                * arrays[f"{branch}_u1"].reshape(-1)
            )
            u_timings.append((time.perf_counter() - u_started) * 1000.0)
            physical[branch][row] = branches[branch]
        gate_up_timings.append((time.perf_counter() - gate_up_started) * 1000.0)
        physical["swiglu_hidden"][row] = (
            silu(branches["gate"]) * branches["up"]
        )
        down_started = time.perf_counter()
        physical["compact_mlp_output"][row] = down.matvec(
            physical["swiglu_hidden"][row]
        )
        down_timings.append((time.perf_counter() - down_started) * 1000.0)
        timings.append((time.perf_counter() - row_started) * 1000.0)
    elapsed = time.perf_counter() - started
    return {
        "threads": threads,
        "rows": args.rows,
        "latency_ms": {
            "mean": float(np.mean(timings)),
            "p95": float(np.percentile(timings, 95)),
        },
        "component_latency_ms": {
            "V_two_pass_per_branch": {
                "mean": float(np.mean(v_timings)),
                "p95": float(np.percentile(v_timings, 95)),
            },
            "U_per_branch": {
                "mean": float(np.mean(u_timings)),
                "p95": float(np.percentile(u_timings, 95)),
            },
            "gate_up": {
                "mean": float(np.mean(gate_up_timings)),
                "p95": float(np.percentile(gate_up_timings, 95)),
            },
            "down": {
                "mean": float(np.mean(down_timings)),
                "p95": float(np.percentile(down_timings, 95)),
            },
        },
        "metrics": {
            name: metrics(physical[name], reference[name])
            for name in physical
        },
        "weight_bytes": int(sum(
            arrays[f"{branch}_{factor}_packed"].nbytes
            for branch in ("gate", "up") for factor in ("V", "U")
        )),
        "working_bytes": int(sum(value.nbytes for value in physical.values())),
        "elapsed_seconds": elapsed,
        "host_max_rss_bytes": resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss * 1024,
        "temperature": temperature(),
        "comparison_baseline_ms": 88.06,
        "interpretation": (
            "Experimental ARM packed-binary factors with per-call INT8 "
            "activation quantization; no dense FP32 factor expansion."
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--down-library", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=(2, 4), required=True)
    parser.add_argument("--rows", type=int, default=16)
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
