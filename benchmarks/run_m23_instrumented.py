"""Matched timing breakdown for the accepted baseline and layer-47 hybrid."""

import argparse
import atexit
import gc
import json
import time
from datetime import datetime
from pathlib import Path

from axengine import _axclrt

from runtime.qwen14b_hybrid_cpu import PROMPT, system_metrics
from runtime.qwen14b_hybrid_persistent_kv import PersistentHybrid
from runtime.qwen14b_hybrid_persistent_kv_m23_layer47 import (
    M23PersistentHybrid,
)


ROOT = Path(__file__).resolve().parents[1]
STAGE = Path("/home/stevef/m23_layer47_20261202")


def add(stats, key, elapsed):
    stats[key] = stats.get(key, 0.0) + elapsed


def instrument_npu(model, stats):
    for layer_index, session in model.npu.items():
        session.m23_layer_index = layer_index
        for name, key in (
            ("_context", "context_ms"),
            ("_upload", "h2d_ms"),
            ("_copy_output_slot_to_input", "d2d_ms"),
            ("_download", "d2h_ms"),
            ("_execute", "execute_ms"),
        ):
            original = getattr(session, name)

            def timed(*args, _original=original, _key=key,
                      _layer=layer_index, **kwargs):
                started = time.perf_counter()
                try:
                    return _original(*args, **kwargs)
                finally:
                    elapsed = (time.perf_counter() - started) * 1000.0
                    add(stats, f"npu_{_key}", elapsed)
                    add(stats, f"npu_layer_{_layer}_{_key}", elapsed)

            setattr(session, name, timed)


def instrument_cpu(model, stats, mode):
    for layer in model.cpu:
        layer._m23_matvec_index = 0
        labels = (
            ("q_proj", "k_proj", "v_proj", "o_proj")
            if mode == "hybrid" and layer.layer == 47
            else (
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            )
        )
        original_matvec = layer._matvec

        def timed_matvec(*args, _original=original_matvec,
                         _layer=layer, _labels=labels):
            index = _layer._m23_matvec_index
            label = _labels[index] if index < len(_labels) else "other"
            started = time.perf_counter()
            try:
                return _original(*args)
            finally:
                elapsed = (time.perf_counter() - started) * 1000.0
                add(stats, f"cpu_{_layer.layer}_{label}_ms", elapsed)
                _layer._m23_matvec_index = index + 1

        layer._matvec = timed_matvec
        original_step = layer.step

        def timed_step(*args, _original=original_step, _layer=layer):
            _layer._m23_matvec_index = 0
            started = time.perf_counter()
            try:
                return _original(*args)
            finally:
                elapsed = (time.perf_counter() - started) * 1000.0
                add(stats, f"cpu_{_layer.layer}_step_ms", elapsed)

        layer.step = timed_step


def instrument_compact(model, stats):
    compact = model.compact
    for factor_name, factor in compact.factors.items():
        original = factor.run

        def timed(*args, _original=original, _name=factor_name,
                  _factor=factor):
            started = time.perf_counter()
            result = _original(*args)
            elapsed = (time.perf_counter() - started) * 1000.0
            add(stats, f"compact_{_name[0]}_{_name[1]}_total_ms", elapsed)
            timing = _factor.timings_ms[-1]
            for label, value in zip(("pre_execute", "execute", "post_execute"),
                                    timing):
                add(
                    stats,
                    f"compact_{_name[0]}_{_name[1]}_{label}_ms",
                    float(value),
                )
            return result

        factor.run = timed

    original_down = compact.down.matvec

    def timed_down(*args):
        started = time.perf_counter()
        try:
            return original_down(*args)
        finally:
            add(
                stats,
                "compact_down_ms",
                (time.perf_counter() - started) * 1000.0,
            )

    compact.down.matvec = timed_down
    original_forward = compact.forward

    def timed_forward(*args):
        started = time.perf_counter()
        try:
            return original_forward(*args)
        finally:
            add(
                stats,
                "compact_forward_ms",
                (time.perf_counter() - started) * 1000.0,
            )

    compact.forward = timed_forward


def instrument_model(model, stats, mode):
    instrument_npu(model, stats)
    instrument_cpu(model, stats, mode)
    if mode == "hybrid":
        instrument_compact(model, stats)

    original_prefill = model.prefill
    original_decode = model.decode
    original_head = model.head.run

    def timed_prefill(*args):
        started = time.perf_counter()
        try:
            return original_prefill(*args)
        finally:
            add(stats, "prefill_total_ms", (time.perf_counter() - started) * 1000.0)

    def timed_decode(*args):
        started = time.perf_counter()
        try:
            return original_decode(*args)
        finally:
            add(stats, "decode_total_ms", (time.perf_counter() - started) * 1000.0)

    def timed_head(*args):
        started = time.perf_counter()
        try:
            return original_head(*args)
        finally:
            add(stats, "head_ms", (time.perf_counter() - started) * 1000.0)

    model.prefill = timed_prefill
    model.decode = timed_decode
    model.head.run = timed_head


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("baseline", "hybrid"), required=True)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()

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

    stats = {}
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    before = system_metrics()
    load_started = time.perf_counter()
    try:
        model.load_npu()
        load_ms = (time.perf_counter() - load_started) * 1000.0
        loaded = system_metrics()
        setup = {
            "load_npu_total_ms": load_ms,
            "compact_switch": (
                model.compact.switch_history[0]
                if args.mode == "hybrid" else None
            ),
        }
        instrument_model(model, stats, args.mode)
        generate_started = time.perf_counter()
        tokens = model.generate(
            PROMPT,
            args.max_new_tokens,
            f"m23_instrumented_{args.mode}_{run_id}",
        )
        generate_ms = (time.perf_counter() - generate_started) * 1000.0
        generated = tokens
        after = system_metrics()
        raw_path = (
            ROOT / "benchmarks"
            / f"qwen14b_hybrid_cpu_runm23_instrumented_"
            f"{args.mode}_{run_id}.json"
        )
        raw = json.loads(raw_path.read_text())
    finally:
        model.close()
        cleanup = system_metrics()
        _axclrt._finalize_axclrt()
        atexit.unregister(_axclrt._finalize_axclrt)
        _axclrt._all_model_instances.clear()
        gc.collect()

    decode_wall = stats.get("decode_total_ms", 0.0)
    accounted_decode = (
        stats.get("npu_context_ms", 0.0)
        + stats.get("npu_h2d_ms", 0.0)
        + stats.get("npu_d2d_ms", 0.0)
        + stats.get("npu_d2h_ms", 0.0)
        + stats.get("npu_execute_ms", 0.0)
        + sum(
            value for key, value in stats.items()
            if key.startswith("cpu_") and key.endswith("_step_ms")
        )
        + stats.get("head_ms", 0.0)
    )
    result = {
        "experiment": "m23_instrumented_decode",
        "mode": args.mode,
        "threads": args.threads,
        "prompt": PROMPT,
        "max_new_tokens": args.max_new_tokens,
        "tokens": generated,
        "response": raw["response"],
        "setup": setup,
        "resource_snapshots": {
            "before": before,
            "loaded": loaded,
            "after_generation": after,
            "after_cleanup": cleanup,
        },
        "timings_ms": stats,
        "decode_wall_ms": decode_wall,
        "decode_accounted_ms": accounted_decode,
        "decode_unaccounted_ms": decode_wall - accounted_decode,
        "generate_wall_ms": generate_ms,
        "raw_result": str(raw_path),
        "raw_decode_stats": raw["decode_stats"],
    }
    args.result.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
