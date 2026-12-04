"""Run the bounded M23 baseline or layer-47 hybrid comparison."""

import argparse
import atexit
import gc
import json
import time
from datetime import datetime
from pathlib import Path

from axengine import _axclrt

from runtime.qwen14b_hybrid_cpu import (
    PROMPT,
    RESULTS,
    system_metrics,
)
from runtime.qwen14b_hybrid_persistent_kv import PersistentHybrid
from runtime.qwen14b_hybrid_persistent_kv_m23_layer47 import (
    M23PersistentHybrid,
)


ROOT = Path(__file__).resolve().parents[1]
STAGE = Path("/home/stevef/m23_layer47_20261202")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("baseline", "hybrid"), required=True)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 2:
        raise ValueError("--repeat must be at least 2 for reset testing")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.mode == "baseline":
        model = PersistentHybrid(threads=args.threads)
    else:
        model = M23PersistentHybrid(
            STAGE / "models/littlebit_compact_v1/layer_47",
            STAGE / "compiled/swiglu_fp32_v1",
            json.loads(
                (STAGE / "models/swiglu_joint_v1/"
                 "joint_calibration_results.json").read_text()
            ),
            ROOT / "runtime/libcpu_matvec_int4.so",
            threads=args.threads,
        )

    runs = []
    compact_index = 0
    before = system_metrics()
    try:
        model.load_npu()
        loaded = system_metrics()
        for repeat in range(1, args.repeat + 1):
            run_name = f"m23_{args.mode}_{run_id}_r{repeat}"
            started = time.perf_counter()
            tokens = model.generate(
                PROMPT, args.max_new_tokens, run_name
            )
            elapsed = time.perf_counter() - started
            raw_path = RESULTS / f"qwen14b_hybrid_cpu_run{run_name}.json"
            raw = json.loads(raw_path.read_text())
            entry = {
                "run": run_name,
                "raw_result": str(raw_path),
                "elapsed_seconds_wrapper": elapsed,
                "raw": raw,
            }
            if args.mode == "hybrid":
                timings = model.compact_layer.compact_mlp_timings_ms
                entry["mlp_timings_ms"] = timings[compact_index:]
                compact_index = len(timings)
            runs.append(entry)
        after_generation = system_metrics()
        cleanup_before = system_metrics()
    finally:
        model.close()
        cleanup_after = system_metrics()
        _axclrt._finalize_axclrt()
        atexit.unregister(_axclrt._finalize_axclrt)
        _axclrt._all_model_instances.clear()
        gc.collect()

    result = {
        "experiment": "m23_persistent_kv_layer47",
        "mode": args.mode,
        "prompt": PROMPT,
        "max_new_tokens": args.max_new_tokens,
        "repeat": args.repeat,
        "threads": args.threads,
        "reset_reproducibility": (
            runs[0]["raw"]["token_ids"] == runs[1]["raw"]["token_ids"]
        ),
        "resource_snapshots": {
            "before": before,
            "loaded": loaded,
            "after_generation": after_generation,
            "cleanup_before": cleanup_before,
            "cleanup_after": cleanup_after,
        },
        "runs": runs,
    }
    if args.mode == "hybrid":
        result["compact_layer"] = 47
        result["compact_mlp_latency_ms"] = [
            item for run in runs for item in run["mlp_timings_ms"]
        ]
    args.result.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
