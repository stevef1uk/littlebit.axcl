"""Exploratory one-row probe of layer-one weights in layer-zero AXModels."""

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


GAIN = 127.0 * 0.007843137718737125
TILE_WIDTH = 256
ACTIVE_THROTTLE_MASK = 0x5
PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS = Path(
    "/home/stevef/littlebit_compact_staging_2b4f0be9/"
    "models/littlebit_compact_v1/layer_01"
)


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
    cpu_temp = subprocess.check_output(
        ["vcgencmd", "measure_temp"], text=True
    ).strip()
    smi = subprocess.run(
        ["/usr/bin/axcl/axcl-smi"],
        capture_output=True,
        text=True,
        check=True,
    )
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, value = line.split(":", 1)
        if name in ("MemAvailable", "SwapTotal", "SwapFree"):
            memory[name] = int(value.strip().split()[0]) * 1024
    cmm_matches = re.findall(
        r"(\d+)\s+MiB\s*/\s*(\d+)\s+MiB", smi.stdout
    )
    npu_temperatures = re.findall(r"\b(\d+)C\b", smi.stdout)
    cmm = None
    if cmm_matches:
        cmm = {
            "used_mib": int(cmm_matches[-1][0]),
            "total_mib": int(cmm_matches[-1][1]),
        }
    return {
        "throttled": throttle,
        "cpu_temperature": cpu_temp,
        "npu_temperature_c": (
            int(npu_temperatures[-1]) if npu_temperatures else None
        ),
        "cmm": cmm,
        "memory_bytes": memory,
        "axcl_smi": smi.stdout,
        "axcl_smi_stderr": smi.stderr,
    }


def unpack_bits(packed, rows, columns):
    raw = np.asarray(packed, dtype="<i4").view(np.uint8)
    raw = raw.reshape(rows, -1)
    bits = np.unpackbits(raw, axis=1, bitorder="little")
    return bits[:, :columns]


def dynamic_qdq(x, scale):
    positive = np.maximum(np.max(x, axis=-1, keepdims=True), 0.0)
    negative = np.maximum(
        np.max(-x, axis=-1, keepdims=True), 0.0
    )
    multiplier = np.maximum(
        np.maximum(
            positive / (127.0 * scale),
            negative / (128.0 * scale),
        ),
        1e-12,
    )
    normalized = x / multiplier
    quantized = np.clip(np.rint(normalized / scale), -128, 127)
    return quantized * scale * multiplier


def residual_qdq(x, scale):
    first = dynamic_qdq(x, scale)
    second = dynamic_qdq(x - first, scale)
    return first + second


def static_qdq(x, scale):
    return np.clip(np.rint(x / scale), -128, 127) * scale


def metrics(actual, reference):
    actual = np.asarray(actual, dtype=np.float64).reshape(-1)
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    difference = actual - reference
    norm_actual = np.linalg.norm(actual)
    norm_reference = np.linalg.norm(reference)
    return {
        "relative_l2": float(
            np.linalg.norm(difference)
            / max(norm_reference, 1e-12)
        ),
        "cosine": float(
            np.dot(actual, reference)
            / max(norm_actual * norm_reference, 1e-12)
        ),
        "mean_absolute_error": float(np.mean(np.abs(difference))),
        "max_absolute_error": float(np.max(np.abs(difference))),
    }


def make_tile_weights(session, bits):
    inputs = session.get_inputs()
    output_width = bits.shape[0]
    weights = {}
    tile_count = 0

    for meta in inputs:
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
        encoded = np.packbits(
            tile.reshape(-1), bitorder="little"
        )
        expected = int(np.prod(meta.shape))
        if encoded.size != expected:
            raise ValueError(
                f"{meta.name}: packed bytes {encoded.size}, "
                f"expected {expected} for shape {meta.shape}"
            )
        weights[meta.name] = np.ascontiguousarray(
            encoded.reshape(meta.shape), dtype=np.uint8
        )
        tile_count += 1

    if tile_count != (output_width + TILE_WIDTH - 1) // TILE_WIDTH:
        raise ValueError(
            f"Found {tile_count} tiles for output width {output_width}"
        )
    return weights


def run_factor(model_path, bits, activation):
    session = None
    try:
        session = axe.InferenceSession(
            str(model_path),
            providers=["AXCLRTExecutionProvider"],
        )
        packed = make_tile_weights(session, bits)
        resident = ResidentWeights(session)
        resident.set_weights(packed)
        loaded_snapshot = snapshot()
        output = resident.run(
            np.ascontiguousarray(activation, dtype=np.float32)
        )[0]
        timings_ms = [float(value) for value in resident.timings]
        return output, timings_ms, loaded_snapshot
    finally:
        if session is not None:
            close_model(session)
            del session
            gc.collect()


def silu(x):
    clipped = np.clip(x, -80.0, 80.0)
    return x / (1.0 + np.exp(-clipped))


def evaluate_branch(branch, arrays, manifest, input_vector, model_dir):
    v_packed = arrays[f"{branch}_V_packed"]
    u_packed = arrays[f"{branch}_U_packed"]
    v_shape = (3712, 5120)
    u_shape = (13824, 3712)
    v_bits = unpack_bits(v_packed, *v_shape)
    u_bits = unpack_bits(u_packed, *u_shape)
    v_weight = 1.0 - 2.0 * v_bits.astype(np.float32)
    u_weight = 1.0 - 2.0 * u_bits.astype(np.float32)

    v2 = arrays[f"{branch}_v2"].reshape(1, 5120)
    u1 = arrays[f"{branch}_u1"].reshape(1, 13824)
    rank_scale = (
        arrays[f"{branch}_v1"] * arrays[f"{branch}_u2"]
    ).reshape(1, 3712)
    scales = manifest[f"{branch}_scales"]

    v_input = residual_qdq(input_vector * v2, scales[0])
    v_reference = (v_input @ v_weight.T) * GAIN
    v_path = (
        "gate" if branch == "gate" else "up",
        "V",
    )
    v_output, v_timing, v_memory = run_factor(
        model_dir / v_path[0] / f"gate14b_factor_V_fp32.axmodel",
        v_bits,
        v_input,
    )

    u_input_reference = static_qdq(
        v_reference * rank_scale, scales[1]
    )
    u_input_physical = static_qdq(
        v_output * rank_scale, scales[1]
    )
    u_reference = (u_input_reference @ u_weight.T) * GAIN * u1
    u_reference_for_physical_input = (
        (u_input_physical @ u_weight.T) * GAIN * u1
    )
    u_output, u_timing, u_memory = run_factor(
        model_dir / v_path[0] / f"gate14b_factor_U_fp32.axmodel",
        u_bits,
        u_input_physical,
    )
    u_output *= u1

    del v_weight, u_weight, v_bits, u_bits
    return {
        "v": {
            "output_metrics": metrics(v_output, v_reference),
            "latency_h2d_engine_d2h_ms": v_timing,
            "loaded_snapshot": v_memory,
        },
        "u": {
            "engine_error_same_input": metrics(
                u_output, u_reference_for_physical_input
            ),
            "branch_output_vs_compact_reference": metrics(
                u_output, u_reference
            ),
            "latency_h2d_engine_d2h_ms": u_timing,
            "loaded_snapshot": u_memory,
        },
        "reference_output": u_reference,
        "physical_output": u_output,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--results-dir", type=Path, default=PROJECT / "benchmarks")
    args = parser.parse_args()

    artifact_dir = args.artifact_dir.resolve()
    manifest_path = artifact_dir / "manifest.json"
    weights_path = artifact_dir / "weights.npz"
    manifest = json.loads(manifest_path.read_text())
    actual_sha = sha256(weights_path)
    if actual_sha != manifest["weights_sha256"]:
        raise ValueError("Compact weight SHA256 does not match manifest")

    args.results_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_path = args.results_dir / (
        f"compact_mlp_layer01_factor_reuse_probe_{run_id}.json"
    )
    if result_path.exists():
        raise FileExistsError(result_path)

    before = snapshot()
    throttle_value = int(before["throttled"].split("=")[1], 16)
    if throttle_value & ACTIVE_THROTTLE_MASK:
        raise RuntimeError(
            f"Active undervoltage/throttling before probe: "
            f"{before['throttled']}"
        )

    rng = np.random.default_rng(args.seed)
    input_vector = rng.standard_normal((1, 5120), dtype=np.float32)
    branch_results = {}
    with np.load(weights_path, allow_pickle=False) as archive:
        arrays = {
            name: archive[name].copy()
            for name in archive.files
        }
        for branch in ("gate", "up"):
            branch_results[branch] = evaluate_branch(
                branch,
                arrays,
                manifest,
                input_vector,
                PROJECT / "models/swiglu_fp32_v1",
            )

    gate = branch_results["gate"]
    up = branch_results["up"]
    hidden_reference = silu(gate["reference_output"]) * up["reference_output"]
    hidden_physical = silu(gate["physical_output"]) * up["physical_output"]
    after = snapshot()

    result = {
        "experiment": "layer01_factor_reuse_probe",
        "interpretation": (
            "Exploratory only: one deterministic synthetic input, existing "
            "layer-zero compiled activation quantization, no layer-one "
            "held-out vectors, and no down projection. Not acceptance evidence."
        ),
        "seed": args.seed,
        "input_shape": list(input_vector.shape),
        "input_distribution": "standard normal synthetic vector",
        "artifact_dir": str(artifact_dir),
        "weights_sha256": actual_sha,
        "compiled_models": {
            "gate_v": str(
                PROJECT / "models/swiglu_fp32_v1/gate/"
                "gate14b_factor_V_fp32.axmodel"
            ),
            "gate_u": str(
                PROJECT / "models/swiglu_fp32_v1/gate/"
                "gate14b_factor_U_fp32.axmodel"
            ),
            "up_v": str(
                PROJECT / "models/swiglu_fp32_v1/up/"
                "gate14b_factor_V_fp32.axmodel"
            ),
            "up_u": str(
                PROJECT / "models/swiglu_fp32_v1/up/"
                "gate14b_factor_U_fp32.axmodel"
            ),
        },
        "gate": {
            "v": gate["v"],
            "u": gate["u"],
            "combined_projection_metrics": gate["u"][
                "branch_output_vs_compact_reference"
            ],
        },
        "up": {
            "v": up["v"],
            "u": up["u"],
            "combined_projection_metrics": up["u"][
                "branch_output_vs_compact_reference"
            ],
        },
        "swiglu_hidden_metrics": metrics(
            hidden_physical, hidden_reference
        ),
        "snapshots": {"before": before, "after": after},
        "npu_sessions_loaded_and_unloaded": 4,
        "down_projection_tested": False,
        "result_path": str(result_path),
        "elapsed_seconds": None,
    }
    result["elapsed_seconds"] = (
        time.perf_counter() - main_start
    )
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)

    after_flags = int(after["throttled"].split("=")[1], 16)
    if after_flags & ACTIVE_THROTTLE_MASK:
        raise RuntimeError(
            f"Active undervoltage/throttling after probe: "
            f"{after['throttled']}; results saved at {result_path}"
        )


main_start = time.perf_counter()
try:
    main()
finally:
    _axclrt._finalize_axclrt()
    atexit.unregister(_axclrt._finalize_axclrt)
    _axclrt._all_model_instances.clear()
    gc.collect()
