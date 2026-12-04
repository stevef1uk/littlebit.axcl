import atexit
import gc
import hashlib
import importlib.util
import json
import statistics
import sys
import time
import types
import copy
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
        "mean_ms": statistics.fmean(values) if values else None,
        "median_ms": float(np.median(values)) if values else None,
        "p95_ms": float(np.percentile(values, 95)) if values else None,
        "samples": values,
    }


def install_decode_profile(draft):
    profile = []
    original_methods = {}
    for session in draft.npu.values():
        original_upload = session.upload
        original_execute = session.execute
        original_copy = session.copy_cache_slot
        original_download = session.download
        original_methods[session] = (
            original_upload,
            original_execute,
            original_copy,
            original_download,
        )

        def upload(self, name, value, _original=original_upload):
            started = time.perf_counter()
            result = _original(name, value)
            elapsed = (time.perf_counter() - started) * 1000.0
            if profile:
                profile[-1]["uploads"][name] += elapsed
            return result

        def execute(self, group, _original=original_execute):
            started = time.perf_counter()
            result = _original(group)
            if profile:
                profile[-1]["npu_execution_ms"] += (
                    time.perf_counter() - started
                ) * 1000.0
            return result

        def copy_cache_slot(
            self, output_name, input_name, position, source=0,
            _original=original_copy,
        ):
            started = time.perf_counter()
            result = _original(output_name, input_name, position, source)
            if profile:
                profile[-1]["kv_slot_copy_ms"] += (
                    time.perf_counter() - started
                ) * 1000.0
            return result

        def download(self, name, group, _original=original_download):
            started = time.perf_counter()
            result = _original(name, group)
            if profile:
                profile[-1]["hidden_d2h_ms"] += (
                    time.perf_counter() - started
                ) * 1000.0
            return result

        session.upload = types.MethodType(upload, session)
        session.execute = types.MethodType(execute, session)
        session.copy_cache_slot = types.MethodType(copy_cache_slot, session)
        session.download = types.MethodType(download, session)

    original_head = draft.head_run

    def head_run(hidden):
        started = time.perf_counter()
        result = original_head(hidden)
        if profile:
            profile[-1]["vocabulary_head_ms"] += (
                time.perf_counter() - started
            ) * 1000.0
        return result

    draft.head_run = head_run
    draft._m41c_fixed_profile = profile

    def restore():
        for session, originals in original_methods.items():
            session.upload, session.execute = originals[0], originals[1]
            session.copy_cache_slot, session.download = (
                originals[2], originals[3]
            )
        draft.head_run = original_head
        draft._m41c_fixed_profile = None

    return profile, restore


def profile_decode_sequence(draft, prompt_ids, valid_ids, count=8):
    draft.reset()
    draft.prefill(prompt_ids)
    profile = draft._m41c_fixed_profile
    for index in range(count):
        token = int(valid_ids[index % len(valid_ids)])
        entry = {
            "uploads": {
                "input": 0.0,
                "indices": 0.0,
                "mask": 0.0,
                "K_cache": 0.0,
                "V_cache": 0.0,
            },
            "npu_execution_ms": 0.0,
            "kv_slot_copy_ms": 0.0,
            "hidden_d2h_ms": 0.0,
            "vocabulary_head_ms": 0.0,
        }
        profile.append(entry)
        started = time.perf_counter()
        draft.decode(token)
        entry["total_ms"] = (time.perf_counter() - started) * 1000.0
        component = (
            sum(entry["uploads"].values())
            + entry["npu_execution_ms"]
            + entry["kv_slot_copy_ms"]
            + entry["hidden_d2h_ms"]
            + entry["vocabulary_head_ms"]
        )
        entry["host_overhead_ms"] = max(0.0, entry["total_ms"] - component)
    return {
        "decode_count": len(profile),
        "components": {
            key: stats([entry[key] for entry in profile])
            for key in (
                "total_ms", "npu_execution_ms", "kv_slot_copy_ms",
                "hidden_d2h_ms", "vocabulary_head_ms", "host_overhead_ms",
            )
        },
        "uploads": {
            name: stats([entry["uploads"][name] for entry in profile])
            for name in profile[0]["uploads"]
        },
        "samples": profile,
    }


def force_nonzero_rejected_slots(draft, start, count, m32):
    if count <= 0:
        return
    item_bytes = m32.KV_DIM * np.dtype(m32.BF16).itemsize
    values = np.full(
        (1, count, m32.KV_DIM), 0.125, dtype=m32.BF16
    )
    observed_nonzero = True
    for layer in range(m32.LAYERS):
        for name in ("K_cache", "V_cache"):
            pointer, size = draft.npu[layer].input_ptr(name)
            offset = start * item_bytes
            if offset + values.nbytes > size:
                raise RuntimeError("M41C rejected-slot bounds failure")
            destination = draft.npu[layer].ffi.cast("char *", pointer) + offset
            draft.npu[layer].check(
                draft.npu[layer].lib.axclrtMemcpy(
                    destination,
                    draft.npu[layer].ffi.cast(
                        "void *", values.ctypes.data
                    ),
                    values.nbytes,
                    draft.npu[layer].lib.AXCL_MEMCPY_HOST_TO_DEVICE,
                ),
                "Write nonzero rejected draft KV suffix",
            )
            observed = np.empty_like(values)
            draft.npu[layer].check(
                draft.npu[layer].lib.axclrtMemcpy(
                    draft.npu[layer].ffi.cast(
                        "void *", observed.ctypes.data
                    ),
                    destination,
                    observed.nbytes,
                    draft.npu[layer].lib.AXCL_MEMCPY_DEVICE_TO_HOST,
                ),
                "Read nonzero rejected draft KV suffix",
            )
            observed_nonzero &= bool(np.array_equal(observed, values))
    return observed_nonzero


def rollback_no_clear(draft, cycle_start, accepted, proposal_count, correction):
    if not 0 <= accepted <= proposal_count:
        raise RuntimeError("M41C rollback count out of range")
    draft.position = cycle_start + accepted
    return draft.decode(correction)


def validate_nonzero_rollback(m40, draft, reference, prompt_ids, draft_valid, m32):
    base = prompt_ids + [int(draft_valid[i % len(draft_valid)]) for i in range(100)]
    def replay(model, ids):
        return np.array(m40.draft_replay(model, ids), copy=True)
    def compare(logits, ids):
        actual = np.array(logits, copy=True)
        position = draft.position
        expected = replay(reference, ids)
        return bool(position == reference.position == len(ids)
                    and np.isfinite(actual).all() and np.isfinite(expected).all()
                    and np.array_equal(actual, expected))
    def exercise(acceptances, continuation_count):
        committed = list(base)
        logits = replay(draft, committed)
        pending = int(draft_valid[23 % len(draft_valid)])
        logits = draft.decode(pending)
        results = []
        for i, accepted in enumerate(acceptances):
            checks = [compare(logits, committed + [pending])]
            proposals = []
            for _ in range(m40.DRAFT_COUNT):
                token = m40.greedy(logits, draft_valid)
                proposals.append(token)
                logits = draft.decode(token)
                checks.append(compare(logits, committed + [pending] + proposals))
            rejected = m40.DRAFT_COUNT - accepted
            nonzero = force_nonzero_rejected_slots(draft, len(committed)+1+accepted, rejected, m32)
            correction = int(draft_valid[(31+i+accepted) % len(draft_valid)])
            logits = rollback_no_clear(draft, len(committed), accepted+1, m40.WIDTH, correction)
            committed += [pending] + proposals[:accepted]
            pending = correction
            checks.append(compare(logits, committed + [pending]))
            results.append({"accepted": accepted, "nonzero_suffix_observed": nonzero,
                            "position": draft.position, "exact_finite_position_checks": checks,
                            "pass": bool(nonzero and all(checks))})
        sequence = committed + [pending]
        continuation = []
        for _ in range(continuation_count):
            token = m40.greedy(logits, draft_valid)
            logits = draft.decode(token)
            sequence.append(token)
            continuation.append(compare(logits, sequence))
        return {"cycles": results, "continuation_checks": continuation,
                "pass": all(r["pass"] for r in results) and all(continuation)}
    scenarios = [exercise([n], 4) for n in (0,1,2)]
    repeated = exercise([0,2,1], 4)
    return {"positions_0_1_2": scenarios, "repeated_rejections_without_reset": repeated,
            "prefix_tokens": len(base), "pass": len(base)>128 and all(x["pass"] for x in scenarios) and repeated["pass"]}


def actual_throughput(config):
    returned = sum(len(v["speculative"]["token_ids"]) for v in config["prompts"].values())
    elapsed = sum(c["cycle_ms"] for v in config["prompts"].values() for c in v["speculative"]["cycles"])
    return {"returned_non_eos_tokens": returned, "cycle_elapsed_ms": elapsed,
            "tokens_per_second": returned * 1000 / elapsed if elapsed else 0.0}


def main():
    m32 = load_module(
        "m41c_fixed_m32", ROOT / "runtime/qwen05b_m32_persistent_kv.py"
    )
    m40 = load_module("m41c_fixed_m40", OUT / "m40_speculative.py")
    m31 = load_module(
        "m41c_fixed_m31", ROOT / "runtime/qwen7b_m31_persistent_kv.py"
    )
    m35 = load_module("m41c_fixed_m35", OUT / "m35_timing.py")
    helper = load_module("m41c_fixed_helper", OUT / "m34b_layer0.py")
    m40.m32 = m32
    runtime = helper.load_runtime()
    metadata = {
        "benchmark": "M41C original M32 draft with logical rollback only",
        "shared_buffers": False,
        "hidden_state_chaining": False,
        "new_draft_buffer_rebinding": False,
        "target_scheduling": {
            "early_head_stop": True,
            "contiguous_kv_commit": True,
        },
    }

    def save_phase(name, payload):
        path = OUT / f"m41c_fixed_{name}_results.json"
        path.write_text(json.dumps(payload, indent=2) + "\n")
        return path

    def cleanup_phase(target, draft):
        if draft is not None:
            draft.close()
        if target is not None:
            target.close()
        gc.collect()
        return runtime.system_metrics()

    def load_pair():
        target = m31.Qwen7B()
        draft = m32.Qwen7B()
        for name in ("LAYERS", "KV_LEN", "KV_DIM", "BF16"):
            setattr(target, name, getattr(m31, name))
        try:
            target.load()
            draft.load()
        except BaseException:
            cleanup_phase(target, draft)
            raise
        if target.tokenizer.get_vocab() != draft.tokenizer.get_vocab():
            raise RuntimeError("Target and draft tokenizers differ")
        return target, draft

    def prompt_ids(tokenizer, prompt):
        text = m40.prompt_text(tokenizer, prompt)
        return [
            int(x) for x in tokenizer.encode(
                text, add_special_tokens=False
            )
        ]

    def target_baselines(target):
        baselines = {}
        for prompt_name, prompt in m40.PROMPTS.items():
            ids = prompt_ids(target.tokenizer, prompt)
            baselines[prompt_name] = m40.target_greedy(
                target, ids, target.valid_ids, m40.MAX_NEW_TOKENS
            )
        return baselines

    baseline_payload = dict(metadata)
    baseline_payload["phase"] = "original_M32_baseline_profile"
    baseline_payload["correctness"] = {
        "status": "profiling_only",
        "pass": True,
    }
    draft = None
    try:
        draft = m32.Qwen7B()
        draft.load()
        ids = prompt_ids(
            draft.tokenizer, m40.PROMPTS["add_numbers"]
        )
        profile, restore_profile = install_decode_profile(draft)
        try:
            baseline = profile_decode_sequence(
                draft, ids, draft.valid_ids
            )
        finally:
            restore_profile()
        immutable_profile = copy.deepcopy(baseline)
        baseline_payload["profile"] = immutable_profile
        baseline_payload["profiling_wrappers_restored"] = (
            draft._m41c_fixed_profile is None
        )
        baseline_payload["resident_metrics"] = runtime.system_metrics()
    except Exception as exc:
        baseline_payload["correctness"] = {
            "status": "failed",
            "pass": False,
            "error": repr(exc),
        }
        raise
    finally:
        save_phase("baseline", baseline_payload)
        baseline_payload["cleanup"] = cleanup_phase(None, draft)
        baseline_payload["cleanup_pass"] = (
            baseline_payload["cleanup"]["cmm_mib"] == 18
        )
        save_phase("baseline_cleanup", {
            "phase": "original_M32_baseline_profile",
            "cleanup": baseline_payload["cleanup"],
            "cleanup_pass": baseline_payload["cleanup_pass"],
        })
        save_phase("baseline", baseline_payload)
        draft = None

    if not baseline_payload["cleanup_pass"]:
        raise RuntimeError(
            f"M41C baseline cleanup failed: {baseline_payload['cleanup']}"
        )

    control_payload = dict(metadata)
    control_payload["phase"] = "matched_M40_AB_control"
    control_payload["correctness"] = {"status": "running", "pass": False}
    target = draft = None
    try:
        target, draft = load_pair()
        baselines = target_baselines(target)
        control = m40.run_configuration(
            "M40_AB_control", True, True, target, draft, m35,
            helper, target.tokenizer, target.valid_ids, draft.valid_ids,
            baselines,
        )
        control["throughput_actual_returned"] = actual_throughput(control)
        control_payload["result"] = control
        control_payload["correctness"] = {
            "status": "passed",
            "pass": True,
            "final_target_ids_match_m31": all(
                value["speculative"]["token_ids"]
                == value["baseline"]["token_ids"]
                for value in control["prompts"].values()
            ),
        }
    except Exception as exc:
        control_payload["correctness"] = {
            "status": "failed",
            "pass": False,
            "error": repr(exc),
        }
        raise
    finally:
        save_phase("control", control_payload)
        control_payload["cleanup"] = cleanup_phase(target, draft)
        control_payload["cleanup_pass"] = (
            control_payload["cleanup"]["cmm_mib"] == 18
        )
        save_phase("control_cleanup", {
            "phase": "matched_M40_AB_control",
            "cleanup": control_payload["cleanup"],
            "cleanup_pass": control_payload["cleanup_pass"],
        })
        save_phase("control", control_payload)
        target = draft = None

    if not control_payload["cleanup_pass"]:
        raise RuntimeError(
            f"M41C control cleanup failed: {control_payload['cleanup']}"
        )
    if not control_payload["correctness"]["pass"]:
        raise RuntimeError("M41C M40 control correctness failed")

    # Independent validation, with no target resident.
    candidate = reference = None
    validation = None
    try:
        candidate = m32.Qwen7B()
        reference = m32.Qwen7B()
        candidate.load()
        reference.load()
        ids = prompt_ids(candidate.tokenizer, m40.PROMPTS["add_numbers"])
        validation = validate_nonzero_rollback(m40, candidate, reference, ids, candidate.valid_ids, m32)
        save_phase("validation", validation)
    finally:
        idle = cleanup_phase(reference, candidate)
        save_phase("validation_cleanup", idle)
    if idle["cmm_mib"] != 18 or not validation["pass"]:
        raise RuntimeError("Independent rollback validation or cleanup failed")

    m40.rollback_draft = (
        lambda draft, cycle_start, accepted, proposal_count, correction:
        rollback_no_clear(
            draft, cycle_start, accepted, proposal_count, correction
        )
    )
    b_payload = dict(metadata)
    b_payload["phase"] = "B_nozero_rollback"
    b_payload["correctness"] = {"status": "running", "pass": False}
    target = draft = None
    try:
        target, draft = load_pair()
        b_payload["rollback_validation"] = validation
        baselines = target_baselines(target)
        config = m40.run_configuration(
            "B_nozero_rollback", True, True, target, draft, m35,
            helper, target.tokenizer, target.valid_ids, draft.valid_ids,
            baselines,
        )
        control = control_payload["result"]
        proposal_ids_exact = all(
            [
                [
                    cycle["proposals"]
                    for cycle in config["prompts"][name]["speculative"]["cycles"]
                ]
                == [
                    cycle["proposals"]
                    for cycle in control["prompts"][name]["speculative"]["cycles"]
                ]
                for name in m40.PROMPTS
            ]
        )
        final_ids_exact = all(
            config["prompts"][name]["speculative"]["token_ids"]
            == control["prompts"][name]["speculative"]["token_ids"]
            for name in m40.PROMPTS
        )
        config["throughput_actual_returned"] = actual_throughput(config)
        final_ids_match_m31 = all(
            config["prompts"][name]["speculative"]["token_ids"]
            == baselines[name]["token_ids"]
            for name in m40.PROMPTS
        )
        b_payload["result"] = config
        b_payload["correctness"] = {
            "status": "passed",
            "pass": (
                validation["pass"]
                and proposal_ids_exact
                and final_ids_exact
                and final_ids_match_m31
            ),
            "finite_logits": validation["pass"],
            "proposal_ids_exact_vs_control": proposal_ids_exact,
            "final_target_ids_exact_vs_control": final_ids_exact,
            "final_target_ids_match_m31": final_ids_match_m31,
        }
    except Exception as exc:
        b_payload["correctness"] = {
            "status": "failed",
            "pass": False,
            "error": repr(exc),
        }
        raise
    finally:
        save_phase("b", b_payload)
        b_payload["cleanup"] = cleanup_phase(target, draft)
        b_payload["cleanup_pass"] = (
            b_payload["cleanup"]["cmm_mib"] == 18
        )
        save_phase("b_cleanup", {
            "phase": "B_nozero_rollback",
            "cleanup": b_payload["cleanup"],
            "cleanup_pass": b_payload["cleanup_pass"],
        })
        save_phase("b", b_payload)
        target = draft = None

    if not b_payload["cleanup_pass"]:
        raise RuntimeError(f"M41C B cleanup failed: {b_payload['cleanup']}")
    if not b_payload["correctness"]["pass"]:
        raise RuntimeError("M41C B correctness failed")

    result = {
        **metadata,
        "phases": {
            "baseline": str(OUT / "m41c_fixed_baseline_results.json"),
            "control": str(OUT / "m41c_fixed_control_results.json"),
            "b": str(OUT / "m41c_fixed_b_results.json"),
        },
        "cleanup": runtime.system_metrics(),
    }
    (OUT / "m41c_fixed_results.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))
    gc.collect()


if __name__ == "__main__":
    main()
