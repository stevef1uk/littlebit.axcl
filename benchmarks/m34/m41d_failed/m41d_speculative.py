import atexit
import gc
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks/m34"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def stats(values):
    values = [float(value) for value in values]
    return {
        "mean_ms": statistics.fmean(values),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "samples": values,
    }


def main():
    fixed = load_module(
        "m41d_fixed", OUT / "m41c_fixed_speculative.py"
    )
    m32 = load_module(
        "m41d_m32", ROOT / "runtime/qwen05b_m32_persistent_kv.py"
    )
    m41d = load_module(
        "m41d_runtime", ROOT / "runtime/qwen05b_m41d_d2d.py"
    )
    m40 = load_module("m41d_m40", OUT / "m40_speculative.py")
    m31 = load_module(
        "m41d_m31", ROOT / "runtime/qwen7b_m31_persistent_kv.py"
    )
    m35 = load_module("m41d_m35", OUT / "m35_timing.py")
    helper = load_module("m41d_helper", OUT / "m34b_layer0.py")
    m40.m32 = m32
    runtime = helper.load_runtime()
    metadata = {
        "benchmark": "M41D M32 versus supplied D2D draft runtime",
        "supplied_runtime": "runtime/qwen05b_m41d_d2d.py",
        "shared_buffers": False,
        "hidden_state_chaining": False,
        "buffer_rebinding": False,
        "target_scheduling": {
            "early_head_stop": True,
            "contiguous_kv_commit": True,
        },
    }

    def save(name, value):
        (OUT / f"m41d_{name}_results.json").write_text(
            json.dumps(value, indent=2) + "\n"
        )

    def configure(model):
        model.LAYERS = m32.LAYERS
        model.HIDDEN = m32.HIDDEN
        model.KV_LEN = m32.KV_LEN
        model.KV_DIM = m32.KV_DIM
        model.BF16 = m32.BF16
        return model

    def prompt_ids(tokenizer, prompt):
        text = m40.prompt_text(tokenizer, prompt)
        return [
            int(x) for x in tokenizer.encode(
                text, add_special_tokens=False
            )
        ]

    def cleanup(*models):
        for model in models:
            if model is not None:
                model.close()
        gc.collect()
        return runtime.system_metrics()

    def compare_logits_phase():
        original = configure(m32.Qwen7B())
        optimized = configure(m41d.Qwen7B())
        checks = []
        try:
            original.load()
            optimized.load()
            ids = prompt_ids(
                original.tokenizer, m40.PROMPTS["add_numbers"]
            )
            if original.tokenizer.get_vocab() != optimized.tokenizer.get_vocab():
                raise RuntimeError("M41D tokenizer mismatch")
            original.reset()
            optimized.reset()
            original_logits = np.array(original.prefill(ids), copy=True)
            optimized_logits = np.array(optimized.prefill(ids), copy=True)
            checks.append({
                "operation": "prefill",
                "finite": bool(
                    np.isfinite(original_logits).all()
                    and np.isfinite(optimized_logits).all()
                ),
                "exact": bool(np.array_equal(
                    original_logits, optimized_logits
                )),
                "original_position": original.position,
                "optimized_position": optimized.position,
            })
            for index in range(8):
                token = int(original.valid_ids[index])
                original_logits = np.array(
                    original.decode(token), copy=True
                )
                optimized_logits = np.array(
                    optimized.decode(token), copy=True
                )
                checks.append({
                    "operation": "decode_after_prefill",
                    "token": token,
                    "finite": bool(
                        np.isfinite(original_logits).all()
                        and np.isfinite(optimized_logits).all()
                    ),
                    "exact": bool(np.array_equal(
                        original_logits, optimized_logits
                    )),
                    "original_position": original.position,
                    "optimized_position": optimized.position,
                })
            result = {
                "checks": checks,
                "pass": all(
                    item["finite"]
                    and item["exact"]
                    and item["original_position"]
                    == item["optimized_position"]
                    for item in checks
                ),
            }
            if not result["pass"]:
                raise RuntimeError(f"M41D sequential mismatch: {result}")
            return result
        finally:
            result = cleanup(original, optimized)
            save("correctness_cleanup", result)
            if result["cmm_mib"] != 18:
                raise RuntimeError(f"M41D correctness cleanup failed: {result}")

    def rollback_phase(factory):
        candidate = configure(factory())
        reference = configure(factory())
        try:
            candidate.load()
            reference.load()
            ids = prompt_ids(
                candidate.tokenizer, m40.PROMPTS["add_numbers"]
            )
            result = fixed.validate_nonzero_rollback(
                m40, candidate, reference, ids, candidate.valid_ids, m32
            )
            if not result["pass"]:
                raise RuntimeError(f"M41D rollback mismatch: {result}")
            return result
        finally:
            result = cleanup(candidate, reference)
            save("rollback_cleanup", result)
            if result["cmm_mib"] != 18:
                raise RuntimeError(f"M41D rollback cleanup failed: {result}")

    def warm_profile(factory):
        model = configure(factory())
        try:
            model.load()
            ids = prompt_ids(
                model.tokenizer, m40.PROMPTS["add_numbers"]
            )
            tokens = [int(model.valid_ids[i]) for i in range(13)]
            model.reset()
            model.prefill(ids)
            for token in tokens[:3]:
                model.decode(token)
            model.reset()
            model.prefill(ids)
            samples = []
            for token in tokens[3:]:
                started = time.perf_counter()
                logits = np.array(model.decode(token), copy=True)
                samples.append({
                    "latency_ms": (
                        time.perf_counter() - started
                    ) * 1000.0,
                    "finite": bool(np.isfinite(logits).all()),
                    "position": model.position,
                })
            return {
                "stats": stats([
                    sample["latency_ms"] for sample in samples
                ]),
                "samples": samples,
            }
        finally:
            result = cleanup(model)
            save("latency_cleanup", result)
            if result["cmm_mib"] != 18:
                raise RuntimeError(f"M41D latency cleanup failed: {result}")

    correctness = {**metadata, "phase": "correctness"}
    try:
        correctness["sequential"] = compare_logits_phase()
        correctness["rollback_original"] = rollback_phase(m32.Qwen7B)
        correctness["rollback_d2d"] = rollback_phase(m41d.Qwen7B)
        correctness["pass"] = True
        save("correctness", correctness)
    except Exception as exc:
        correctness["pass"] = False
        correctness["error"] = repr(exc)
        save("correctness", correctness)
        raise

    latency = {**metadata, "phase": "matched_warm_decode_latency"}
    try:
        latency["original"] = warm_profile(m32.Qwen7B)
        latency["d2d"] = warm_profile(m41d.Qwen7B)
        latency["pass"] = all(
            sample["finite"]
            for side in ("original", "d2d")
            for sample in latency[side]["samples"]
        )
        if not latency["pass"]:
            raise RuntimeError("M41D warm decode produced non-finite logits")
        save("latency", latency)
    except Exception as exc:
        latency["pass"] = False
        latency["error"] = repr(exc)
        save("latency", latency)
        raise

    def target_baselines(target):
        result = {}
        for name, prompt in m40.PROMPTS.items():
            ids = prompt_ids(target.tokenizer, prompt)
            result[name] = m40.target_greedy(
                target, ids, target.valid_ids, m40.MAX_NEW_TOKENS
            )
        return result

    def run_speculative(factory, name, rollback):
        target = m31.Qwen7B()
        draft = configure(factory())
        target.LAYERS = m31.LAYERS
        target.KV_LEN = m31.KV_LEN
        target.KV_DIM = m31.KV_DIM
        target.BF16 = m31.BF16
        try:
            target.load()
            draft.load()
            if target.tokenizer.get_vocab() != draft.tokenizer.get_vocab():
                raise RuntimeError("M41D speculative tokenizer mismatch")
            baselines = target_baselines(target)
            m40.rollback_draft = rollback
            result = m40.run_configuration(
                name, True, True, target, draft, m35, helper,
                target.tokenizer, target.valid_ids, draft.valid_ids,
                baselines,
            )
            result["throughput_actual_returned"] = (
                fixed.actual_throughput(result)
            )
            return result
        finally:
            cleanup_result = cleanup(target, draft)
            save(f"{name}_cleanup", cleanup_result)
            if cleanup_result["cmm_mib"] != 18:
                raise RuntimeError(
                    f"M41D {name} cleanup failed: {cleanup_result}"
                )

    control = {**metadata, "phase": "matched_M40_AB_control"}
    try:
        control["result"] = run_speculative(
            m32.Qwen7B, "control", m40.rollback_draft
        )
        control["pass"] = True
        save("control", control)
    except Exception as exc:
        control["pass"] = False
        control["error"] = repr(exc)
        save("control", control)
        raise

    d2d = {**metadata, "phase": "M41D_D2D_speculative"}
    try:
        d2d["result"] = run_speculative(
            m41d.Qwen7B,
            "d2d",
            lambda draft, cycle_start, accepted, proposal_count, correction:
            fixed.rollback_no_clear(
                draft, cycle_start, accepted, proposal_count, correction
            ),
        )
        control_result = control["result"]
        d2d_result = d2d["result"]
        proposal_exact = all(
            [
                [
                    cycle["proposals"]
                    for cycle in d2d_result["prompts"][name]["speculative"]["cycles"]
                ]
                == [
                    cycle["proposals"]
                    for cycle in control_result["prompts"][name]["speculative"]["cycles"]
                ]
                for name in m40.PROMPTS
            ]
        )
        final_exact = all(
            d2d_result["prompts"][name]["speculative"]["token_ids"]
            == control_result["prompts"][name]["speculative"]["token_ids"]
            for name in m40.PROMPTS
        )
        d2d["correctness"] = {
            "proposal_ids_exact": proposal_exact,
            "final_token_ids_exact": final_exact,
            "pass": proposal_exact and final_exact,
        }
        if not d2d["correctness"]["pass"]:
            raise RuntimeError("M41D proposal/final token mismatch")
        save("d2d", d2d)
    except Exception as exc:
        d2d["pass"] = False
        d2d["error"] = repr(exc)
        save("d2d", d2d)
        raise
    finally:
        final_cleanup = runtime.system_metrics()
        save("final_cleanup", final_cleanup)
        if final_cleanup["cmm_mib"] != 18:
            raise RuntimeError(f"M41D final cleanup failed: {final_cleanup}")
        runtime._axclrt._finalize_axclrt()
        atexit.unregister(runtime._axclrt._finalize_axclrt)
        runtime._axclrt._all_model_instances.clear()
        gc.collect()


if __name__ == "__main__":
    main()
