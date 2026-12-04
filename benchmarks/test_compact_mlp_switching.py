"""Measure reusable compact-layer weight switching on the Raspberry Pi."""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from runtime.compact_mlp_physical import CompactManifest, CompactMLPPhysical


def cmm_used():
    try:
        output = subprocess.run(
            ["/usr/bin/axcl/axcl-smi"],
            capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    matches = re.findall(r"(\d+)\s*MiB\s*/\s*(\d+)\s*MiB", output)
    return int(matches[-1][0]) if matches else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer1", type=Path, required=True)
    parser.add_argument("--layer2", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--graph-calibration", type=Path, required=True)
    parser.add_argument("--down-library", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=3)
    args = parser.parse_args()

    layer1 = CompactManifest(args.layer1)
    layer2 = CompactManifest(args.layer2)
    compatibility = {
        "same_dimensions": (
            layer1.hidden == layer2.hidden
            and layer1.intermediate == layer2.intermediate
            and layer1.rank == layer2.rank
        ),
        "layer1": layer1.manifest["layer"],
        "layer2": layer2.manifest["layer"],
        "layer2_reference_validation": "not_claimed",
    }
    if not compatibility["same_dimensions"]:
        raise ValueError("Layer manifests are incompatible with shared graphs")

    calibration = json.loads(args.graph_calibration.read_text())
    runtime = CompactMLPPhysical(
        args.model_dir,
        args.down_library,
        calibration,
    )
    rng = np.random.default_rng(20261201)
    inputs = rng.standard_normal((args.rows, layer1.hidden), dtype=np.float32)
    snapshots = []
    outputs = {}
    try:
        for directory in (args.layer1, args.layer2, args.layer1):
            started = time.perf_counter()
            switch = runtime.load_layer(directory)
            runtime.set_down_kernel(args.down_library)
            output = np.stack([runtime.forward(row) for row in inputs])
            elapsed = (time.perf_counter() - started) * 1000.0
            key = str(CompactManifest(directory).manifest["layer"])
            outputs.setdefault(key, []).append(output)
            snapshots.append({
                "layer": key,
                "switch": switch,
                "total_switch_and_rows_ms": elapsed,
                "cmm_mib": cmm_used(),
            })
    finally:
        runtime.close()

    repeated = np.max(np.abs(outputs[str(layer1.manifest["layer"])][0]
                             - outputs[str(layer1.manifest["layer"])][1]))
    print(json.dumps({
        "experiment": "compact_mlp_weight_switching",
        "compatibility": compatibility,
        "snapshots": snapshots,
        "total_weight_transfer_bytes": runtime.transfer_bytes,
        "layer1_repeat_max_absolute_difference": float(repeated),
        "stale_state_check": {
            "passed": bool(repeated == 0.0),
            "meaning": "same layer reloaded after layer2 reproduced its output",
        },
    }, indent=2))


if __name__ == "__main__":
    main()
