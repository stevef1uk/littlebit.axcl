"""Bounded layer-47 compact MLP validation on the AX8850."""

import argparse
import gc
import hashlib
import json
import resource
import subprocess
import time
from pathlib import Path

import numpy as np

from runtime.compact_down_int4 import compact_down_fp32
from runtime.compact_mlp_physical import (
    CompactManifest,
    CompactMLPPhysical,
    GAIN,
    _dynamic_codes,
    _pack_tiles,
    _silu,
    _static_codes,
    _unpack_bits,
)


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CMM_TOTAL = 7040
SAFE_BUDGET_MIB = 254
EXPECTED_INTEGRATION_OVERHEAD_MIB = 64


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def host_rss_mib():
    status = Path("/proc/self/status").read_text()
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024.0
    return None


def snapshot():
    smi = subprocess.run(
        ["/usr/bin/axcl/axcl-smi"],
        capture_output=True,
        text=True,
        check=True,
    )
    import re

    matches = re.findall(
        r"(\d+)\s*MiB\s*/\s*(\d+)\s*MiB", smi.stdout
    )
    match = next(
        (candidate for candidate in matches if int(candidate[1]) == 7040),
        None,
    )
    if not match:
        raise RuntimeError("Unable to parse AXCL CMM usage")
    return {
        "cmm_used_mib": int(match[0]),
        "cmm_total_mib": int(match[1]),
        "rss_mib": host_rss_mib(),
        "max_rss_mib": resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss / 1024.0,
        "throttled": subprocess.run(
            ["vcgencmd", "get_throttled"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip(),
    }


def software_reference(manifest, arrays, inputs, graph_scales):
    """Independent NumPy reference; it does not call CompactMLPPhysical."""
    outputs = []
    for x in inputs:
        branches = {}
        for branch, scales in (
            ("gate", manifest.gate_scales),
            ("up", manifest.up_scales),
        ):
            v = 1.0 - 2.0 * _unpack_bits(
                arrays[f"{branch}_V_packed"],
                manifest.rank,
                manifest.hidden,
            ).astype(np.float32)
            u = 1.0 - 2.0 * _unpack_bits(
                arrays[f"{branch}_U_packed"],
                manifest.intermediate,
                manifest.rank,
            ).astype(np.float32)
            v_input = x.reshape(1, -1) * arrays[f"{branch}_v2"]
            first, first_scale = _dynamic_codes(v_input, scales[0])
            first_value = first.astype(np.float32) * first_scale
            second, second_scale = _dynamic_codes(
                v_input - first_value, scales[0]
            )
            v_output = np.zeros((1, manifest.rank), dtype=np.float32)
            for codes, effective_scale in (
                (first, first_scale),
                (second, second_scale),
            ):
                v_output += (
                    (codes.astype(np.float32) * effective_scale)
                    @ v.T
                )
            v_output *= GAIN
            v_output *= arrays[f"{branch}_v1"] * arrays[f"{branch}_u2"]
            u_codes = _static_codes(v_output, scales[1])
            u_output = (
                (u_codes.astype(np.float32) * scales[1])
                @ u.T
            )
            u_output *= GAIN
            branches[branch] = (
                u_output * arrays[f"{branch}_u1"]
            ).reshape(-1)
        hidden = _silu(branches["gate"]) * branches["up"]
        outputs.append(
            compact_down_fp32(
                hidden.reshape(1, -1),
                arrays["down_packed"],
                arrays["down_scales"],
            )[0]
        )
    return np.stack(outputs)


def metrics(actual, expected):
    difference = actual.astype(np.float64) - expected.astype(np.float64)
    row_actual = actual.reshape(actual.shape[0], -1).astype(np.float64)
    row_expected = expected.reshape(expected.shape[0], -1).astype(np.float64)
    cosine = np.sum(row_actual * row_expected, axis=1) / np.maximum(
        np.linalg.norm(row_actual, axis=1)
        * np.linalg.norm(row_expected, axis=1),
        1e-12,
    )
    return {
        "relative_l2": float(
            np.linalg.norm(difference)
            / max(np.linalg.norm(expected), 1e-12)
        ),
        "mean_row_cosine": float(np.mean(cosine)),
        "max_absolute": float(np.max(np.abs(difference))),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--graph-calibration", type=Path, required=True)
    parser.add_argument("--down-library", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()

    manifest = CompactManifest(args.layer)
    selected_layer = int(manifest.manifest["layer"])
    if selected_layer != 47:
        raise ValueError(f"Expected selected layer 47, got {selected_layer}")
    calibration = json.loads(args.graph_calibration.read_text())
    with np.load(args.layer / "weights.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    rng = np.random.default_rng(20261202)
    inputs = rng.standard_normal(
        (args.rows, manifest.hidden), dtype=np.float32
    )
    expected = software_reference(
        manifest, arrays, inputs, calibration
    )

    before = snapshot()
    if before["cmm_total_mib"] != EXPECTED_CMM_TOTAL:
        raise RuntimeError(f"Unexpected CMM total: {before}")
    runtime = None
    forward_ms = []
    outputs = []
    snapshots = {"before": before}
    try:
        runtime = CompactMLPPhysical(
            args.model_dir,
            args.down_library,
            calibration,
            threads=args.threads,
        )
        snapshots["graphs_loaded"] = snapshot()
        switch = runtime.load_layer(args.layer)
        runtime.set_down_kernel(args.down_library)
        snapshots["weights_loaded"] = snapshot()
        for row in inputs:
            started = time.perf_counter()
            outputs.append(runtime.forward(row))
            forward_ms.append((time.perf_counter() - started) * 1000.0)
        outputs = np.stack(outputs)
        snapshots["after_forwards"] = snapshot()
        peak_cmm = max(
            item["cmm_used_mib"] for item in snapshots.values()
        )
        isolated_delta = peak_cmm - before["cmm_used_mib"]
        gate_total = isolated_delta + EXPECTED_INTEGRATION_OVERHEAD_MIB
        safety_gate = {
            "baseline_cmm_mib": before["cmm_used_mib"],
            "peak_isolated_cmm_mib": peak_cmm,
            "isolated_delta_mib": isolated_delta,
            "expected_integration_overhead_mib": EXPECTED_INTEGRATION_OVERHEAD_MIB,
            "nominal_budget_mib": SAFE_BUDGET_MIB,
            "projected_total_delta_mib": gate_total,
            "passed": gate_total <= SAFE_BUDGET_MIB,
        }
        if not safety_gate["passed"]:
            raise RuntimeError(f"CMM safety gate failed: {safety_gate}")
        result = {
            "experiment": "m23_layer47_physical_mlp",
            "layer": selected_layer,
            "rows": args.rows,
            "threads": args.threads,
            "manifest_sha256": sha256(args.layer / "manifest.json"),
            "weights_sha256": sha256(args.layer / "weights.npz"),
            "compiled_graphs": sorted(
                str(path) for path in args.model_dir.rglob("*.axmodel")
            ),
            "graph_count": len(runtime.factors),
            "manifest_payload_bytes": manifest.weight_bytes,
            "factor_upload_bytes": switch["weight_bytes"],
            "runtime_array_bytes": int(
                sum(value.nbytes for value in arrays.values())
            ),
            "switch": switch,
            "software_reference": {
                "implementation": "independent NumPy packed-factor reference",
                "input_seed": 20261202,
            },
            "metrics_vs_software_reference": metrics(outputs, expected),
            "forward_latency_ms": {
                "values": forward_ms,
                "mean": float(np.mean(forward_ms)),
                "p95": float(np.percentile(forward_ms, 95)),
            },
            "safety_gate": safety_gate,
            "snapshots": snapshots,
        }
    finally:
        if runtime is not None:
            runtime.close()
        gc.collect()
    result["snapshots"]["after_cleanup"] = snapshot()
    result["cmm_cleanup_delta_mib"] = (
        result["snapshots"]["after_cleanup"]["cmm_used_mib"]
        - result["snapshots"]["before"]["cmm_used_mib"]
    )
    args.result.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
