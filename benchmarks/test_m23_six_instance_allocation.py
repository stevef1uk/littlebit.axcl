"""Measure six resident compact MLP instances without full-model integration."""

import argparse
import gc
import hashlib
import json
import resource
import subprocess
import time
from pathlib import Path

import numpy as np

from benchmarks.test_m23_layer47_physical_mlp import (
    metrics,
    software_reference,
)
from runtime.compact_mlp_physical import CompactManifest, CompactMLPPhysical


SAFE_BUDGET_MIB = 254
INTEGRATION_ALLOWANCE_MIB = 64


def snapshot():
    import re

    smi = subprocess.run(
        ["/usr/bin/axcl/axcl-smi"],
        capture_output=True,
        text=True,
        check=True,
    )
    matches = re.findall(
        r"(\d+)\s*MiB\s*/\s*(\d+)\s*MiB", smi.stdout
    )
    match = next(
        candidate for candidate in matches if int(candidate[1]) == 7040
    )
    rss = None
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            rss = int(line.split()[1]) / 1024.0
            break
    return {
        "cmm_used_mib": int(match[0]),
        "cmm_total_mib": int(match[1]),
        "rss_mib": rss,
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


def output_digest(value):
    return hashlib.sha256(
        np.ascontiguousarray(value, dtype=np.float32).tobytes()
    ).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--graph-calibration", type=Path, required=True)
    parser.add_argument("--down-library", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    calibration = json.loads(args.graph_calibration.read_text())
    before = snapshot()
    instances = []
    records = []
    vectors = {}
    baseline_outputs = {}
    peak_cmm = before["cmm_used_mib"]
    try:
        for layer in range(42, 48):
            directory = args.layers_root / f"layer_{layer}"
            manifest = CompactManifest(directory)
            instance = CompactMLPPhysical(
                args.model_dir,
                args.down_library,
                calibration,
                threads=args.threads,
            )
            after_create = snapshot()
            switch = instance.load_layer(directory)
            instance.set_down_kernel(args.down_library)
            after_weights = snapshot()
            rng = np.random.default_rng(20261202 + layer)
            vector = rng.standard_normal(
                manifest.hidden, dtype=np.float32
            )
            expected = software_reference(
                manifest,
                instance.arrays,
                vector.reshape(1, -1),
                calibration,
            )[0]
            started = time.perf_counter()
            actual = instance.forward(vector)
            execution_ms = (time.perf_counter() - started) * 1000.0
            after_execution = snapshot()
            instances.append(instance)
            vectors[layer] = vector
            baseline_outputs[layer] = actual.copy()
            peak_cmm = max(
                peak_cmm,
                after_create["cmm_used_mib"],
                after_weights["cmm_used_mib"],
                after_execution["cmm_used_mib"],
            )
            projected_delta = (
                peak_cmm - before["cmm_used_mib"]
                + INTEGRATION_ALLOWANCE_MIB
            )
            record = {
                "layer": layer,
                "manifest_payload_bytes": manifest.weight_bytes,
                "switch": switch,
                "factor_handles_total": len(instances) * 4,
                "after_create": after_create,
                "after_weights": after_weights,
                "after_execution": after_execution,
                "execution_ms": execution_ms,
                "software_metrics": metrics(
                    actual.reshape(1, -1),
                    expected.reshape(1, -1),
                ),
                "output_digest": output_digest(actual),
                "projected_delta_with_allowance_mib": projected_delta,
                "safety_gate_passed": projected_delta <= SAFE_BUDGET_MIB,
            }
            records.append(record)
            if not record["safety_gate_passed"]:
                raise RuntimeError(
                    f"CMM safety gate failed after layer {layer}: {record}"
                )

        repeat_checks = []
        for layer, instance in zip(range(42, 48), instances):
            repeat = instance.forward(vectors[layer])
            repeat_checks.append({
                "layer": layer,
                "same_instance_repeat": (
                    output_digest(repeat) == output_digest(
                        baseline_outputs[layer]
                    )
                ),
                "digest": output_digest(repeat),
            })
        cross_instance_isolation = all(
            item["same_instance_repeat"] for item in repeat_checks
        )
    finally:
        cleanup_snapshots = []
        for layer, instance in reversed(
            list(zip(range(42, 48), instances))
        ):
            instance.close()
            gc.collect()
            cleanup_snapshots.append({
                "closed_layer": layer,
                "snapshot": snapshot(),
            })

    result = {
        "experiment": "m23_six_instance_allocation",
        "layers": list(range(42, 48)),
        "threads": args.threads,
        "before": before,
        "records": records,
        "peak_cmm_mib": peak_cmm,
        "incremental_peak_cmm_mib": (
            peak_cmm - before["cmm_used_mib"]
        ),
        "nominal_budget_mib": SAFE_BUDGET_MIB,
        "integration_allowance_mib": INTEGRATION_ALLOWANCE_MIB,
        "repeat_checks": repeat_checks,
        "cross_instance_isolation": cross_instance_isolation,
        "cleanup_snapshots": cleanup_snapshots,
        "after_cleanup": snapshot(),
    }
    args.result.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
