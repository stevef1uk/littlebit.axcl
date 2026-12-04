"""Run the complete compact layer-one MLP through AX8850 factors and ARM INT4."""

import argparse
import atexit
import gc
import json
import resource
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from axengine import _axclrt

from benchmarks.test_compact_layer1_factor_grid import (
    DEFAULT_ARTIFACTS,
    DEFAULT_CALIBRATION,
    DEFAULT_MODELS,
    DEFAULT_REFERENCE,
    GAIN,
    ROOT,
    FactorRunner,
    check_safe_state,
    dynamic_codes,
    sha256,
    silu,
    snapshot,
    static_codes,
    timing_summary,
    unpack_bits,
)
from runtime.compact_down_int4 import (
    CompactDownINT4,
    compact_down_fp32,
)


def metrics(actual, reference):
    actual64 = np.asarray(actual, dtype=np.float64)
    reference64 = np.asarray(reference, dtype=np.float64)
    difference = actual64 - reference64
    actual_rows = actual64.reshape(actual64.shape[0], -1)
    reference_rows = reference64.reshape(reference64.shape[0], -1)
    row_dots = np.sum(actual_rows * reference_rows, axis=1)
    row_norms = (
        np.linalg.norm(actual_rows, axis=1)
        * np.linalg.norm(reference_rows, axis=1)
    )
    relative_token_error = (
        np.abs(difference) / np.maximum(np.abs(reference64), 1e-8)
    )
    return {
        "relative_l2": float(
            np.linalg.norm(difference)
            / max(np.linalg.norm(reference64), 1e-12)
        ),
        "mean_row_cosine": float(
            np.mean(row_dots / np.maximum(row_norms, 1e-12))
        ),
        "mean_absolute_error": float(np.mean(np.abs(difference))),
        "maximum_absolute_error": float(np.max(np.abs(difference))),
        "relative_token_error_p95": float(
            np.percentile(relative_token_error, 95)
        ),
        "relative_token_error_max": float(np.max(relative_token_error)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODELS)
    parser.add_argument(
        "--calibration", type=Path, default=DEFAULT_CALIBRATION
    )
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--results-dir", type=Path, default=ROOT / "benchmarks"
    )
    args = parser.parse_args()
    if not 1 <= args.rows <= 256:
        raise ValueError("--rows must be between 1 and 256")

    artifact_dir = args.artifact_dir.resolve()
    manifest = json.loads((artifact_dir / "manifest.json").read_text())
    weights_path = artifact_dir / "weights.npz"
    weights_sha = sha256(weights_path)
    if weights_sha != manifest["weights_sha256"]:
        raise ValueError("compact weight SHA256 does not match manifest")
    reference_sha = sha256(args.reference)
    if reference_sha != (
        "efceaab46cc142025959e9e9d8d8296e2b4917e81bdb7170bea3fd654d052045"
    ):
        raise ValueError("reference NPZ SHA256 does not match expected value")
    calibration = json.loads(args.calibration.read_text())
    with np.load(weights_path, allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    reference_fields = (
        "input", "gate", "up", "swiglu_hidden",
        "compact_mlp_output", "teacher_mlp_output", "sample_indices",
    )
    with np.load(args.reference, allow_pickle=False) as archive:
        reference = {
            name: archive[name][:args.rows].copy()
            for name in reference_fields
        }

    before = snapshot()
    check_safe_state(before)
    runners = {}
    try:
        for branch in ("gate", "up"):
            factor_data = (
                ("V", arrays[f"{branch}_V_packed"], 3712, 5120),
                ("U", arrays[f"{branch}_U_packed"], 13824, 3712),
            )
            for factor, packed, rows, columns in factor_data:
                bits = unpack_bits(packed, rows, columns)
                model_path = (
                    args.model_dir / branch
                    / f"gate14b_factor_{factor}_fp32.axmodel"
                )
                runner = FactorRunner(model_path)
                runners[(branch, factor)] = runner
                runner.set_weights(bits)
                del bits
                gc.collect()

        loaded = snapshot()
        check_safe_state(loaded)
        down = CompactDownINT4(
            ROOT / "runtime/libcpu_matvec_int4.so",
            arrays["down_packed"],
            arrays["down_scales"],
            threads=args.threads,
        )
        physical_gate = np.empty_like(reference["gate"])
        physical_up = np.empty_like(reference["up"])
        physical_hidden = np.empty_like(reference["swiglu_hidden"])
        physical_mlp = np.empty_like(reference["compact_mlp_output"])
        down_latencies_ms = []
        mlp_latencies_ms = []
        progress = []
        total_started = time.perf_counter()

        for row, input_vector in enumerate(reference["input"]):
            row_started = time.perf_counter()
            branch_outputs = {}
            for branch in ("gate", "up"):
                compact_v_scale, compact_u_scale = manifest[
                    f"{branch}_scales"
                ]
                graph_scales = calibration[f"{branch}_scales"]
                v2 = arrays[f"{branch}_v2"].reshape(1, 5120)
                rank_scale = (
                    arrays[f"{branch}_v1"] * arrays[f"{branch}_u2"]
                ).reshape(1, 3712)
                u1 = arrays[f"{branch}_u1"].reshape(1, 13824)

                v_input = input_vector.reshape(1, 5120) * v2
                first_codes, first_scale = dynamic_codes(
                    v_input, compact_v_scale
                )
                first_dequantized = (
                    first_codes.astype(np.float32) * first_scale
                )
                second_codes, second_scale = dynamic_codes(
                    v_input - first_dequantized, compact_v_scale
                )
                physical_v = np.zeros((1, 3712), dtype=np.float32)
                graph_v_scale = float(graph_scales["V_input"])
                for codes, effective_scale in (
                    (first_codes, first_scale),
                    (second_codes, second_scale),
                ):
                    graph_input = codes.astype(np.float32) * graph_v_scale
                    graph_output = runners[(branch, "V")].run(graph_input)
                    physical_v += (
                        graph_output * (effective_scale / graph_v_scale)
                    )

                u_codes = static_codes(
                    physical_v * rank_scale, compact_u_scale
                )
                graph_u_scale = float(graph_scales["U_input"])
                graph_u_input = u_codes.astype(np.float32) * graph_u_scale
                graph_u_output = runners[(branch, "U")].run(graph_u_input)
                branch_output = (
                    graph_u_output
                    * (compact_u_scale / graph_u_scale)
                    * u1
                )
                branch_outputs[branch] = branch_output[0]

            physical_gate[row] = branch_outputs["gate"]
            physical_up[row] = branch_outputs["up"]
            hidden = silu(branch_outputs["gate"]) * branch_outputs["up"]
            physical_hidden[row] = hidden
            down_started = time.perf_counter()
            physical_mlp[row] = down.matvec(hidden)
            down_latencies_ms.append(
                (time.perf_counter() - down_started) * 1000
            )
            mlp_latencies_ms.append(
                (time.perf_counter() - row_started) * 1000
            )

            if (row + 1) % 16 == 0:
                state = snapshot()
                check_safe_state(state)
                progress.append({"completed_rows": row + 1, **state})
                del branch_outputs
                gc.collect()

        inference_seconds = time.perf_counter() - total_started
        for runner in runners.values():
            runner.close()
        released = snapshot()
        check_safe_state(released)
    finally:
        for runner in runners.values():
            runner.close()

    fp32_parts = []
    fp32_reference_progress = []
    fp32_reference_seconds = 0.0
    for start in range(0, args.rows, 8):
        stop = min(start + 8, args.rows)
        reference_started = time.perf_counter()
        fp32_parts.append(
            compact_down_fp32(
                physical_hidden[start:stop],
                arrays["down_packed"],
                arrays["down_scales"],
            )
        )
        fp32_reference_seconds += time.perf_counter() - reference_started
        state = snapshot()
        check_safe_state(state)
        fp32_reference_progress.append(
            {"completed_rows": stop, **state}
        )
    fp32_physical_hidden_output = np.concatenate(fp32_parts, axis=0)

    result_dir = args.results_dir.resolve()
    result_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_path = result_dir / f"compact_layer01_physical_mlp_{run_id}.json"
    arrays_path = result_dir / f"compact_layer01_physical_mlp_{run_id}.npz"
    if result_path.exists() or arrays_path.exists():
        raise FileExistsError(result_path)

    mlp_latency = np.asarray(mlp_latencies_ms, dtype=np.float64)
    down_latency = np.asarray(down_latencies_ms, dtype=np.float64)
    maximum_rss_bytes = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss * 1024
    np.savez_compressed(
        arrays_path,
        sample_indices=reference["sample_indices"],
        physical_gate=physical_gate,
        physical_up=physical_up,
        physical_hidden=physical_hidden,
        physical_mlp=physical_mlp,
        fp32_down_on_physical_hidden=fp32_physical_hidden_output,
        compact_mlp_reference=reference["compact_mlp_output"],
        teacher_mlp_reference=reference["teacher_mlp_output"],
    )

    metrics_report = {
        "gate_physical_vs_frozen_reference": metrics(
            physical_gate, reference["gate"]
        ),
        "up_physical_vs_frozen_reference": metrics(
            physical_up, reference["up"]
        ),
        "swiglu_physical_vs_frozen_reference": metrics(
            physical_hidden, reference["swiglu_hidden"]
        ),
        "fp32_down_on_physical_hidden_vs_compact_reference": metrics(
            fp32_physical_hidden_output, reference["compact_mlp_output"]
        ),
        "native_down_vs_fp32_down_on_same_physical_hidden": metrics(
            physical_mlp, fp32_physical_hidden_output
        ),
        "physical_mlp_vs_compact_reference": metrics(
            physical_mlp, reference["compact_mlp_output"]
        ),
        "compact_reference_vs_teacher": metrics(
            reference["compact_mlp_output"],
            reference["teacher_mlp_output"],
        ),
        "physical_mlp_vs_teacher": metrics(
            physical_mlp, reference["teacher_mlp_output"]
        ),
    }
    component_timings = {
        f"{branch}_{factor}": timing_summary(
            runners[(branch, factor)].call_timings_ms
        )
        for branch in ("gate", "up")
        for factor in ("V", "U")
    }
    result = {
        "experiment": "compact_layer01_physical_mlp",
        "interpretation": (
            "End-to-end physical layer-one MLP: existing resident FP32-output "
            "AXModels execute compact V/U factors using exact graph-grid "
            "mapping; the existing ARM INT4 kernel executes the compact G32 "
            "down weights and adds per-group INT8 activation quantization."
        ),
        "rows": args.rows,
        "sample_indices": reference["sample_indices"].tolist(),
        "weights_sha256": weights_sha,
        "reference_sha256": reference_sha,
        "native_kernel_sha256": sha256(
            ROOT / "runtime/libcpu_matvec_int4.so"
        ),
        "metrics": metrics_report,
        "latency_ms": {
            "complete_mlp": {
                "mean": float(np.mean(mlp_latency)),
                "median": float(np.median(mlp_latency)),
                "p95": float(np.percentile(mlp_latency, 95)),
                "minimum": float(np.min(mlp_latency)),
                "maximum": float(np.max(mlp_latency)),
            },
            "down_kernel": {
                "mean": float(np.mean(down_latency)),
                "median": float(np.median(down_latency)),
                "p95": float(np.percentile(down_latency, 95)),
            },
        },
        "component_timings": component_timings,
        "inference_seconds": inference_seconds,
        "fp32_reference_seconds": fp32_reference_seconds,
        "host_max_rss_bytes": maximum_rss_bytes,
        "snapshots": {
            "before": before,
            "loaded": loaded,
            "inference_progress": progress,
            "released": released,
            "fp32_reference_progress": fp32_reference_progress,
        },
        "result_arrays": str(arrays_path),
        "result_json": str(result_path),
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        _axclrt._finalize_axclrt()
        atexit.unregister(_axclrt._finalize_axclrt)
        _axclrt._all_model_instances.clear()
        gc.collect()
