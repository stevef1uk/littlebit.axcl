"""Compare compact layer-one down weights with the ARM INT4 matvec kernel."""

import argparse
import gc
import hashlib
import json
import re
import resource
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from runtime.compact_down_int4 import (
    CompactDownINT4,
    compact_down_fp32,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS = Path(
    "/home/stevef/littlebit_compact_staging_2b4f0be9/"
    "models/littlebit_compact_v1/layer_01"
)
DEFAULT_REFERENCE = Path("/home/stevef/layer01_reference.npz")
ACTIVE_THROTTLE_MASK = 0x5


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot():
    throttle = subprocess.check_output(
        ["vcgencmd", "get_throttled"], text=True
    ).strip()
    cpu_temperature = subprocess.check_output(
        ["vcgencmd", "measure_temp"], text=True
    ).strip()
    smi = subprocess.run(
        ["/usr/bin/axcl/axcl-smi"],
        capture_output=True,
        text=True,
        check=True,
    )
    cmm_matches = re.findall(
        r"(\d+)\s+MiB\s*/\s*(\d+)\s+MiB", smi.stdout
    )
    npu_temperatures = re.findall(r"\b(\d+)C\b", smi.stdout)
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, value = line.split(":", 1)
        if name in ("MemAvailable", "SwapTotal", "SwapFree"):
            memory[name] = int(value.strip().split()[0]) * 1024
    return {
        "throttled": throttle,
        "cpu_temperature": cpu_temperature,
        "npu_temperature_c": (
            int(npu_temperatures[-1]) if npu_temperatures else None
        ),
        "cmm": (
            {
                "used_mib": int(cmm_matches[-1][0]),
                "total_mib": int(cmm_matches[-1][1]),
            }
            if cmm_matches else None
        ),
        "memory_bytes": memory,
        "axcl_smi": smi.stdout,
        "axcl_smi_stderr": smi.stderr,
    }


def check_safe_state(state):
    flags = int(state["throttled"].split("=")[1], 16)
    if flags & ACTIVE_THROTTLE_MASK:
        raise RuntimeError(
            f"Active undervoltage/throttling detected: {state['throttled']}"
        )


def metrics(actual, reference):
    actual64 = np.asarray(actual, dtype=np.float64)
    reference64 = np.asarray(reference, dtype=np.float64)
    difference = actual64 - reference64
    flat_actual = actual64.reshape(-1)
    flat_reference = reference64.reshape(-1)
    denominator = np.linalg.norm(flat_reference)
    row_actual = actual64.reshape(actual64.shape[0], -1)
    row_reference = reference64.reshape(reference64.shape[0], -1)
    row_dots = np.sum(row_actual * row_reference, axis=1)
    row_norms = (
        np.linalg.norm(row_actual, axis=1)
        * np.linalg.norm(row_reference, axis=1)
    )
    token_error = (
        np.abs(difference)
        / np.maximum(np.abs(reference64), 1e-8)
    )
    return {
        "relative_l2": float(
            np.linalg.norm(difference) / max(denominator, 1e-12)
        ),
        "mean_row_cosine": float(
            np.mean(row_dots / np.maximum(row_norms, 1e-12))
        ),
        "mean_absolute_error": float(np.mean(np.abs(difference))),
        "maximum_absolute_error": float(np.max(np.abs(difference))),
        "relative_token_error_p95": float(np.percentile(token_error, 95)),
        "relative_token_error_max": float(np.max(token_error)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--rows", type=int, default=2)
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
    actual_sha = sha256(weights_path)
    if actual_sha != manifest["weights_sha256"]:
        raise ValueError("compact weight SHA256 does not match manifest")
    if sha256(args.reference) != (
        "efceaab46cc142025959e9e9d8d8296e2b4917e81bdb7170bea3fd654d052045"
    ):
        raise ValueError("reference NPZ SHA256 does not match expected value")

    with np.load(weights_path, allow_pickle=False) as archive:
        packed = archive["down_packed"].copy()
        scales = archive["down_scales"].copy()
    with np.load(args.reference, allow_pickle=False) as archive:
        hidden = archive["swiglu_hidden"][:args.rows].copy()
        compact_reference = archive["compact_mlp_output"][
            :args.rows
        ].copy()
        sample_indices = archive["sample_indices"][:args.rows].copy()

    before = snapshot()
    check_safe_state(before)
    started = time.perf_counter()
    fp32_parts = []
    reference_snapshots = []
    fp32_seconds = 0.0
    for start in range(0, args.rows, 8):
        stop = min(start + 8, args.rows)
        reference_started = time.perf_counter()
        fp32_parts.append(
            compact_down_fp32(hidden[start:stop], packed, scales)
        )
        fp32_seconds += time.perf_counter() - reference_started
        state = snapshot()
        check_safe_state(state)
        reference_snapshots.append(
            {"completed_rows": stop, **state}
        )
    fp32_reference = np.concatenate(fp32_parts, axis=0)

    kernel = CompactDownINT4(
        ROOT / "runtime/libcpu_matvec_int4.so",
        packed,
        scales,
        threads=args.threads,
    )
    converted_bytes = kernel.weights.nbytes
    conversion_payload_bytes = packed.nbytes + scales.nbytes
    latencies_ms = []
    outputs = []
    snapshots = []
    for row, vector in enumerate(hidden):
        call_started = time.perf_counter()
        outputs.append(kernel.matvec(vector))
        latencies_ms.append(
            (time.perf_counter() - call_started) * 1000
        )
        if (row + 1) % 16 == 0 or row + 1 == args.rows:
            state = snapshot()
            check_safe_state(state)
            snapshots.append({"completed_rows": row + 1, **state})
            available = state["memory_bytes"]["MemAvailable"]
            if available < 1024**3:
                raise RuntimeError(
                    "Available host RAM fell below 1 GiB; stopping"
                )

    kernel_output = np.stack(outputs)
    elapsed_seconds = time.perf_counter() - started
    after = snapshots[-1] if snapshots else before
    result_dir = args.results_dir.resolve()
    result_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_path = result_dir / f"compact_down_layer01_int4_{run_id}.json"
    arrays_path = result_dir / f"compact_down_layer01_int4_{run_id}.npz"
    if result_path.exists() or arrays_path.exists():
        raise FileExistsError(result_path)

    np.savez_compressed(
        arrays_path,
        sample_indices=sample_indices,
        compact_reference=compact_reference,
        fp32_weight_reference=fp32_reference,
        kernel_output=kernel_output,
    )
    maximum_rss_bytes = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss * 1024
    latency_array = np.asarray(latencies_ms, dtype=np.float64)
    result = {
        "experiment": "compact_down_layer01_int4",
        "interpretation": (
            "The streaming FP32 reference uses compact signed INT4 weights "
            "without activation quantization. The ARM kernel adds its own "
            "per-group INT8 activation quantization."
        ),
        "rows": args.rows,
        "sample_indices": sample_indices.tolist(),
        "weights_sha256": actual_sha,
        "reference_sha256": sha256(args.reference),
        "native_kernel_sha256": sha256(
            ROOT / "runtime/libcpu_matvec_int4.so"
        ),
        "original_compact_weight_bytes": conversion_payload_bytes,
        "native_repacked_weight_bytes": converted_bytes,
        "native_repacked_weight_mib": converted_bytes / 2**20,
        "repack_expansion_bytes": converted_bytes - conversion_payload_bytes,
        "repack_expansion_ratio": (
            converted_bytes / conversion_payload_bytes
        ),
        "fp32_reference_seconds": fp32_seconds,
        "fp32_reference_vs_compact_output": metrics(
            fp32_reference, compact_reference
        ),
        "native_kernel_vs_fp32_reference": metrics(
            kernel_output, fp32_reference
        ),
        "native_kernel_vs_compact_output": metrics(
            kernel_output, compact_reference
        ),
        "kernel_latency_ms": {
            "mean": float(np.mean(latency_array)),
            "median": float(np.median(latency_array)),
            "p95": float(np.percentile(latency_array, 95)),
            "minimum": float(np.min(latency_array)),
            "maximum": float(np.max(latency_array)),
        },
        "threads": args.threads,
        "host_max_rss_bytes": maximum_rss_bytes,
        "elapsed_seconds": elapsed_seconds,
        "snapshots": {
            "before": before,
            "fp32_reference_progress": reference_snapshots,
            "kernel_progress": snapshots,
            "after": after,
        },
        "result_arrays": str(arrays_path),
        "result_json": str(result_path),
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    gc.collect()


if __name__ == "__main__":
    main()
