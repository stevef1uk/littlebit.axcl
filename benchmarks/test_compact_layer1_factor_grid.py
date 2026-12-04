"""Test layer-one factor reuse with explicit graph-grid activation mapping."""

import argparse
import atexit
import gc
import hashlib
import json
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import axengine as axe
from axengine import _axclrt

from runtime.qwen14b_hybrid_cpu import close_model
from runtime.resident_tiled import ResidentWeights


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS = Path(
    "/home/stevef/littlebit_compact_staging_2b4f0be9/"
    "models/littlebit_compact_v1/layer_01"
)
DEFAULT_REFERENCE = Path("/home/stevef/layer01_reference.npz")
DEFAULT_MODELS = ROOT / "models/swiglu_fp32_v1"
DEFAULT_CALIBRATION = (
    ROOT / "models/swiglu_joint_v1/joint_calibration_results.json"
)
GAIN = 127.0 * 0.007843137718737125
TILE_WIDTH = 256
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
    if state["memory_bytes"]["MemAvailable"] < 1024**3:
        raise RuntimeError("Available host RAM fell below 1 GiB; stopping")


def unpack_bits(packed, rows, columns):
    raw = np.asarray(packed, dtype="<i4").view(np.uint8)
    raw = raw.reshape(rows, -1)
    bits = np.unpackbits(raw, axis=1, bitorder="little")
    return bits[:, :columns]


def pack_tiles(session, bits):
    packed = {}
    output_width = bits.shape[0]
    count = 0
    for meta in session.get_inputs():
        if meta.name == "input":
            continue
        match = re.fullmatch(r"[VU]_tile(\d+)_packed", meta.name)
        if match is None:
            raise ValueError(f"Unexpected packed input: {meta.name}")
        tile_index = int(match.group(1))
        start = tile_index * TILE_WIDTH
        stop = min(start + TILE_WIDTH, output_width)
        if start >= output_width:
            raise ValueError(f"Tile exceeds output width: {meta.name}")
        tile = bits.T[:, start:stop]
        encoded = np.packbits(tile.reshape(-1), bitorder="little")
        expected = int(np.prod(meta.shape))
        if encoded.size != expected:
            raise ValueError(
                f"{meta.name}: got {encoded.size} bytes, expected {expected}"
            )
        packed[meta.name] = np.ascontiguousarray(
            encoded.reshape(meta.shape), dtype=meta.dtype
        )
        count += 1
    expected_count = (output_width + TILE_WIDTH - 1) // TILE_WIDTH
    if count != expected_count:
        raise ValueError(f"Found {count} tiles, expected {expected_count}")
    return packed


class FactorRunner:
    def __init__(self, path):
        self.path = Path(path)
        self.session = axe.InferenceSession(
            str(self.path),
            providers=["AXCLRTExecutionProvider"],
        )
        self.resident = None
        self.call_timings_ms = []

    def set_weights(self, bits):
        self.resident = ResidentWeights(self.session)
        self.resident.set_weights(pack_tiles(self.session, bits))

    def run(self, activation):
        if self.resident is None:
            raise RuntimeError(f"{self.path} weights are not resident")
        output = self.resident.run(
            np.ascontiguousarray(activation, dtype=np.float32)
        )[0]
        self.call_timings_ms.append(
            [float(value) for value in self.resident.timings]
        )
        if not np.isfinite(output).all():
            raise FloatingPointError(f"{self.path} produced nonfinite output")
        return output

    def close(self):
        if self.session is not None:
            session = self.session
            self.session = None
            self.resident = None
            close_model(session)
            gc.collect()


def dynamic_codes(values, scale):
    positive = np.maximum(np.max(values, axis=-1, keepdims=True), 0.0)
    negative = np.maximum(
        np.max(-values, axis=-1, keepdims=True), 0.0
    )
    multiplier = np.maximum(
        np.maximum(
            positive / (127.0 * scale),
            negative / (128.0 * scale),
        ),
        1e-12,
    )
    effective_scale = (multiplier * scale).astype(np.float32)
    codes = np.clip(
        np.rint((values / multiplier) / scale), -128, 127
    ).astype(np.int8)
    return codes, effective_scale


def static_codes(values, scale):
    return np.clip(np.rint(values / scale), -128, 127).astype(np.int8)


def silu(values):
    values = np.asarray(values, dtype=np.float32)
    return values / (1.0 + np.exp(-np.clip(values, -80.0, 80.0)))


def metrics(actual, reference):
    actual64 = np.asarray(actual, dtype=np.float64)
    reference64 = np.asarray(reference, dtype=np.float64)
    difference = actual64 - reference64
    norm_reference = np.linalg.norm(reference64)
    return {
        "relative_l2": float(
            np.linalg.norm(difference) / max(norm_reference, 1e-12)
        ),
        "cosine": float(
            np.sum(actual64 * reference64)
            / max(
                np.linalg.norm(actual64) * norm_reference,
                1e-12,
            )
        ),
        "mean_absolute_error": float(np.mean(np.abs(difference))),
        "maximum_absolute_error": float(np.max(np.abs(difference))),
    }


def timing_summary(values):
    timings = np.asarray(values, dtype=np.float64)
    names = ("host_to_device_ms", "engine_ms", "device_to_host_ms")
    return {
        name: {
            "mean": float(np.mean(timings[:, index])),
            "p95": float(np.percentile(timings[:, index], 95)),
        }
        for index, name in enumerate(names)
    }


def evaluate_branch(
    branch,
    arrays,
    compact_scales,
    graph_scales,
    reference,
    sample_indices,
    v_runner,
    u_runner,
):
    v_bits = unpack_bits(arrays[f"{branch}_V_packed"], 3712, 5120)
    u_bits = unpack_bits(arrays[f"{branch}_U_packed"], 13824, 3712)
    v_weight = 1.0 - 2.0 * v_bits.astype(np.float32)
    u_weight = 1.0 - 2.0 * u_bits.astype(np.float32)
    v2 = arrays[f"{branch}_v2"].reshape(1, 5120)
    u1 = arrays[f"{branch}_u1"].reshape(1, 13824)
    rank_scale = (
        arrays[f"{branch}_v1"] * arrays[f"{branch}_u2"]
    ).reshape(1, 3712)
    compact_v_scale, compact_u_scale = compact_scales
    graph_v_scale = float(graph_scales["V_input"])
    graph_u_scale = float(graph_scales["U_input"])
    input_rows = reference["input"]
    expected_branch = reference[branch]
    physical_branch = np.empty_like(expected_branch)
    software_branch = np.empty_like(expected_branch)
    physical_v_rows = np.empty((len(input_rows), 3712), dtype=np.float32)
    software_v_rows = np.empty_like(physical_v_rows)
    same_input_u_rows = np.empty_like(expected_branch)
    safety_snapshots = []

    for row, input_vector in enumerate(input_rows):
        v_input = input_vector.reshape(1, 5120) * v2
        first_codes, first_scale = dynamic_codes(
            v_input, compact_v_scale
        )
        first_dequantized = first_codes.astype(np.float32) * first_scale
        residual = v_input - first_dequantized
        second_codes, second_scale = dynamic_codes(
            residual, compact_v_scale
        )
        second_dequantized = second_codes.astype(np.float32) * second_scale

        physical_v = np.zeros((1, 3712), dtype=np.float32)
        for codes, effective_scale in (
            (first_codes, first_scale),
            (second_codes, second_scale),
        ):
            graph_input = codes.astype(np.float32) * graph_v_scale
            graph_output = v_runner.run(graph_input)
            physical_v += graph_output * (effective_scale / graph_v_scale)

        software_v = (
            (first_dequantized + second_dequantized) @ v_weight.T
        ) * GAIN
        physical_v_rows[row] = physical_v[0]
        software_v_rows[row] = software_v[0]

        physical_u_codes = static_codes(
            physical_v * rank_scale, compact_u_scale
        )
        physical_u_input = (
            physical_u_codes.astype(np.float32) * compact_u_scale
        )
        graph_u_input = physical_u_codes.astype(np.float32) * graph_u_scale
        graph_u_output = u_runner.run(graph_u_input)
        physical_output = (
            graph_u_output * (compact_u_scale / graph_u_scale) * u1
        )
        same_input_u = (
            (physical_u_input @ u_weight.T) * GAIN * u1
        )
        physical_branch[row] = physical_output[0]
        same_input_u_rows[row] = same_input_u[0]

        software_u_codes = static_codes(
            software_v * rank_scale, compact_u_scale
        )
        software_u_input = (
            software_u_codes.astype(np.float32) * compact_u_scale
        )
        software_branch[row] = (
            (software_u_input @ u_weight.T) * GAIN * u1
        )[0]

        if (row + 1) % 16 == 0:
            state = snapshot()
            check_safe_state(state)
            safety_snapshots.append(
                {"completed_rows": row + 1, **state}
            )
        if (row + 1) % 16 == 0:
            del physical_u_input, graph_u_input, graph_u_output
            gc.collect()

    return {
        "physical_branch": physical_branch,
        "software_branch": software_branch,
        "physical_v": physical_v_rows,
        "software_v": software_v_rows,
        "same_input_u": same_input_u_rows,
        "metrics": {
            "v_physical_vs_compact_stage": metrics(
                physical_v_rows, software_v_rows
            ),
            "u_physical_vs_software_same_input": metrics(
                physical_branch, same_input_u_rows
            ),
            "software_branch_vs_frozen_reference": metrics(
                software_branch, expected_branch
            ),
            "physical_branch_vs_frozen_reference": metrics(
                physical_branch, expected_branch
            ),
        },
        "timings": {
            "V": timing_summary(v_runner.call_timings_ms),
            "U": timing_summary(u_runner.call_timings_ms),
        },
        "safety_snapshots": safety_snapshots,
        "sample_indices": sample_indices.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODELS)
    parser.add_argument(
        "--calibration", type=Path, default=DEFAULT_CALIBRATION
    )
    parser.add_argument("--rows", type=int, default=2)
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
    with np.load(args.reference, allow_pickle=False) as archive:
        reference = {
            name: archive[name][:args.rows].copy()
            for name in (
                "input", "gate", "up", "swiglu_hidden",
                "sample_indices",
            )
        }

    before = snapshot()
    check_safe_state(before)
    runners = {}
    try:
        for branch in ("gate", "up"):
            v_bits = unpack_bits(
                arrays[f"{branch}_V_packed"], 3712, 5120
            )
            u_bits = unpack_bits(
                arrays[f"{branch}_U_packed"], 13824, 3712
            )
            runner_specs = (
                ("V", v_bits, 3712),
                ("U", u_bits, 13824),
            )
            for factor, bits, _ in runner_specs:
                model_path = (
                    args.model_dir / branch
                    / f"gate14b_factor_{factor}_fp32.axmodel"
                )
                runner = FactorRunner(model_path)
                runners[(branch, factor)] = runner
                runner.set_weights(bits)
            del v_bits, u_bits
            gc.collect()

        loaded = snapshot()
        check_safe_state(loaded)
        results = {}
        branch_arrays = {}
        for branch in ("gate", "up"):
            branch_results = evaluate_branch(
                branch,
                arrays,
                manifest[f"{branch}_scales"],
                calibration[f"{branch}_scales"],
                reference,
                reference["sample_indices"],
                runners[(branch, "V")],
                runners[(branch, "U")],
            )
            branch_arrays[branch] = branch_results
            results[branch] = {
                "metrics": branch_results["metrics"],
                "timings": branch_results["timings"],
            }
        physical_hidden = (
            silu(branch_arrays["gate"]["physical_branch"])
            * branch_arrays["up"]["physical_branch"]
        )
        hidden_metrics = metrics(
            physical_hidden, reference["swiglu_hidden"]
        )
        for runner in runners.values():
            runner.close()
        released = snapshot()
        check_safe_state(released)
    finally:
        for runner in runners.values():
            runner.close()

    result_dir = args.results_dir.resolve()
    result_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_path = result_dir / f"compact_layer01_factor_grid_{run_id}.json"
    arrays_path = result_dir / f"compact_layer01_factor_grid_{run_id}.npz"
    if result_path.exists() or arrays_path.exists():
        raise FileExistsError(result_path)
    np.savez_compressed(
        arrays_path,
        sample_indices=reference["sample_indices"],
        gate_physical=branch_arrays["gate"]["physical_branch"],
        up_physical=branch_arrays["up"]["physical_branch"],
        gate_reference=reference["gate"],
        up_reference=reference["up"],
        gate_v_physical=branch_arrays["gate"]["physical_v"],
        gate_v_software=branch_arrays["gate"]["software_v"],
        up_v_physical=branch_arrays["up"]["physical_v"],
        up_v_software=branch_arrays["up"]["software_v"],
        swiglu_physical=physical_hidden,
        swiglu_reference=reference["swiglu_hidden"],
    )
    result = {
        "experiment": "compact_layer01_factor_grid",
        "interpretation": (
            "Experimental reuse of the layer-zero FP32-output factor "
            "AXModels. Host quantization codes are mapped to the graph input "
            "grid; graph outputs are rescaled to the layer-one compact "
            "arithmetic. This does not alter compiled models."
        ),
        "rows": args.rows,
        "sample_indices": reference["sample_indices"].tolist(),
        "weights_sha256": weights_sha,
        "reference_sha256": reference_sha,
        "graph_calibration": calibration,
        "activation_mapping": {
            "graph_input_zero_point": 0,
            "matmul_weight_scale": 2.0 / 255.0,
            "graph_output": "FP32 accumulator, scale 1, zero point 0",
            "input": "graph_input = integer_code * graph_input_scale",
            "output": (
                "layer1_output = graph_output * "
                "layer1_effective_activation_scale / graph_input_scale"
            ),
        },
        "gate": results["gate"],
        "up": results["up"],
        "safety_snapshots": {
            "gate": branch_arrays["gate"]["safety_snapshots"],
            "up": branch_arrays["up"]["safety_snapshots"],
        },
        "swiglu_hidden_physical_vs_reference": hidden_metrics,
        "snapshots": {
            "before": before,
            "loaded": loaded,
            "released": released,
        },
        "sessions_loaded_and_unloaded": len(runners),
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
