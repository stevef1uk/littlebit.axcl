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
    draft._m41c_profile = profile

    def restore():
        for session, originals in original_methods.items():
            session.upload, session.execute = originals[0], originals[1]
            session.copy_cache_slot, session.download = (
                originals[2], originals[3]
            )
        draft.head_run = original_head
        draft._m41c_profile = None

    return profile, restore


def profile_decode_sequence(draft, prompt_ids, valid_ids, count=8):
    draft.reset()
    draft.prefill(prompt_ids)
    profile = draft._m41c_profile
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
            observed_nonzero &= bool(np.any(observed != 0))
    return observed_nonzero


def rollback_no_clear(draft, cycle_start, accepted, proposal_count, correction):
    if not 0 <= accepted <= proposal_count:
        raise RuntimeError("M41C rollback count out of range")
    draft.position = cycle_start + accepted
    return draft.decode(correction)


def validate_nonzero_rollback(
    m40, candidate, reference, prompt_ids, draft_valid, m32
):
    base = prompt_ids + [
        int(draft_valid[index % len(draft_valid)]) for index in range(100)
    ]
    scenarios = []
    for accepted in (0, 1, 2):
        candidate_logits = m40.draft_replay(candidate, base)
        pending = int(draft_valid[11 % len(draft_valid)])
        reference_logits = m40.draft_replay(reference, base)
        candidate_logits = np.array(
            candidate.decode(pending), copy=True
        )
        candidate_positions = [candidate.position]
        reference_logits = m40.draft_replay(
            reference, base + [pending]
        )
        proposals = []
        for _ in range(m40.DRAFT_COUNT):
            if not np.isfinite(candidate_logits).all():
                raise RuntimeError("Non-finite candidate proposal logits")
            token = m40.greedy(candidate_logits, draft_valid)
            proposals.append(token)
            candidate_logits = np.array(
                candidate.decode(token), copy=True
            )
            candidate_positions.append(candidate.position)
            reference_token = m40.greedy(reference_logits, draft_valid)
            if token != reference_token:
                raise RuntimeError("Candidate/reference proposal mismatch")
            reference_logits = m40.draft_replay(
                reference, base + [pending] + proposals
            )
        rejected = m40.DRAFT_COUNT - accepted
        nonzero = force_nonzero_rejected_slots(
            candidate, len(base) + 1 + accepted, rejected, m32
        )
        correction = int(draft_valid[(accepted + 17) % len(draft_valid)])
        candidate_rollback_logits = np.array(
            rollback_no_clear(
                candidate, len(base), accepted + 1,
                m40.WIDTH, correction
            ),
            copy=True,
        )
        committed = base + [pending] + proposals[:accepted] + [correction]
        reference_rollback_logits = np.array(
            m40.draft_replay(reference, committed), copy=True
        )
        continuation = m40.greedy(candidate_rollback_logits, draft_valid)
        candidate_continuation_logits = np.array(
            candidate.decode(continuation), copy=True
        )
        reference_continuation_logits = np.array(
            m40.draft_replay(
                reference, committed + [continuation]
            ),
            copy=True,
        )
        scenarios.append({
            "accepted": accepted,
            "rejected_suffix_tokens": rejected,
            "nonzero_suffix_observed": nonzero,
            "rollback_position": candidate.position - 1,
            "continuation_position": candidate.position,
            "expected_rollback_position": len(committed) - 1,
            "expected_continuation_position": len(committed),
            "candidate_positions": candidate_positions,
            "sequence_lengths_match": (
                candidate.position == len(committed)
            )
            and len(committed) == len(base) + accepted + 2,
            "finite_logits": bool(
                np.isfinite(candidate_rollback_logits).all()
                and np.isfinite(reference_rollback_logits).all()
                and np.isfinite(candidate_continuation_logits).all()
                and np.isfinite(reference_continuation_logits).all()
            ),
            "exact_logits": bool(np.array_equal(
                candidate_rollback_logits, reference_rollback_logits
            )),
            "exact_continuation_logits": bool(np.array_equal(
                candidate_continuation_logits,
                reference_continuation_logits,
            )),
            "proposal_ids_exact": True,
        })

    repeated = []
    candidate_logits = m40.draft_replay(candidate, base)
    committed_prefix = list(base)
    pending = None
    for index, accepted in enumerate((0, 2, 1)):
        if pending is None:
            pending = int(draft_valid[23 % len(draft_valid)])
            candidate_logits = np.array(
                candidate.decode(pending), copy=True
            )
            candidate_positions = [candidate.position]
        else:
            candidate_positions = [candidate.position]
        if not np.isfinite(candidate_logits).all():
            raise RuntimeError("Non-finite draft logits before proposals")
        proposals = []
        reference_logits = np.array(
            m40.draft_replay(reference, committed_prefix + [pending]),
            copy=True,
        )
        reference_proposals = []
        for _ in range(m40.DRAFT_COUNT):
            token = m40.greedy(candidate_logits, draft_valid)
            proposals.append(token)
            candidate_logits = np.array(
                candidate.decode(token), copy=True
            )
            candidate_positions.append(candidate.position)
            reference_proposals.append(
                m40.greedy(reference_logits, draft_valid)
            )
            reference_logits = np.array(
                m40.draft_replay(
                    reference,
                    committed_prefix + [pending] + reference_proposals,
                ),
                copy=True,
            )
        if proposals != reference_proposals:
            raise RuntimeError("Repeated candidate/reference proposal mismatch")
        rejected = m40.DRAFT_COUNT - accepted
        nonzero = force_nonzero_rejected_slots(
            candidate, len(committed_prefix) + 1 + accepted, rejected, m32
        )
        correction = int(draft_valid[(31 + index) % len(draft_valid)])
        cycle_start = len(committed_prefix)
        candidate_rollback_logits = np.array(
            rollback_no_clear(
                candidate, cycle_start, accepted + 1,
                m40.WIDTH, correction
            ),
            copy=True,
        )
        reference_sequence = (
            committed_prefix + [pending] + proposals[:accepted]
            + [correction]
        )
        reference_rollback_logits = np.array(
            m40.draft_replay(reference, reference_sequence),
            copy=True,
        )
        continuation = m40.greedy(
            candidate_rollback_logits, draft_valid
        )
        candidate_continuation_logits = np.array(
            candidate.decode(continuation), copy=True
        )
        reference_continuation_logits = np.array(
            m40.draft_replay(
                reference, reference_sequence + [continuation]
            ),
            copy=True,
        )
        repeated.append({
            "accepted": accepted,
            "rejected_suffix_tokens": rejected,
            "nonzero_suffix_observed": nonzero,
            "candidate_position": candidate.position,
            "expected_position": len(reference_sequence) + 1,
            "candidate_positions": candidate_positions,
            "sequence_lengths_match": (
                candidate.position == len(reference_sequence) + 1
            ),
            "finite_logits": bool(
                np.isfinite(candidate_rollback_logits).all()
                and np.isfinite(reference_rollback_logits).all()
                and np.isfinite(candidate_continuation_logits).all()
                and np.isfinite(reference_continuation_logits).all()
            ),
            "exact_logits": bool(np.array_equal(
                candidate_rollback_logits, reference_rollback_logits
            )),
            "exact_continuation_logits": bool(np.array_equal(
                candidate_continuation_logits,
                reference_continuation_logits,
            )),
            "proposal_ids_exact": proposals == reference_proposals,
        })
        committed_prefix = (
            committed_prefix + [pending] + proposals[:accepted]
            + [correction]
        )
        pending = continuation
        candidate_logits = candidate_continuation_logits
    scenario_pass = all(
        item["nonzero_suffix_observed"]
        and item["sequence_lengths_match"]
        and item["finite_logits"]
        and item["exact_logits"]
        and item["exact_continuation_logits"]
        and item["proposal_ids_exact"]
        for item in scenarios
    )
    repeated_pass = all(
        item["nonzero_suffix_observed"]
        and item["sequence_lengths_match"]
        and item["finite_logits"]
        and item["exact_logits"]
        and item["exact_continuation_logits"]
        and item["proposal_ids_exact"]
        for item in repeated
    )
    return {
        "positions_0_1_2": scenarios,
        "repeated_rejections_without_reset": repeated,
        "prefix_exceeds_128": len(base) > 128,
        "pass": scenario_pass and repeated_pass and len(base) > 128,
    }


def main():
    m32 = load_module(
        "m41c_m32", ROOT / "runtime/qwen05b_m32_persistent_kv.py"
    )
    m40 = load_module("m41c_m40", OUT / "m40_speculative.py")
    m31 = load_module(
        "m41c_m31", ROOT / "runtime/qwen7b_m31_persistent_kv.py"
    )
    m35 = load_module("m41c_m35", OUT / "m35_timing.py")
    helper = load_module("m41c_helper", OUT / "m34b_layer0.py")
    m40.m32 = m32
    runtime = helper.load_runtime()
    metadata = {
        "benchmark": "M41C original M32 draft with logical rollback only",
        "shared_buffers": False,
        "hidden_state_chaining": False,
        "buffer_rebinding": False,
        "target_scheduling": {
            "early_head_stop": True,
            "contiguous_kv_commit": True,
        },
    }

    def save_phase(name, payload):
        path = OUT / f"m41c_{name}_results.json"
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
        draft = configure_draft(m32.Qwen7B())
        target.LAYERS = m31.LAYERS
        target.KV_LEN = m31.KV_LEN
        target.KV_DIM = m31.KV_DIM
        target.BF16 = m31.BF16
        draft.LAYERS = m32.LAYERS
        draft.KV_LEN = m32.KV_LEN
        draft.KV_DIM = m32.KV_DIM
        draft.BF16 = m32.BF16
        target.load()
        draft.load()
        if target.tokenizer.get_vocab() != draft.tokenizer.get_vocab():
            raise RuntimeError("Target and draft tokenizers differ")
        return target, draft

    def configure_draft(draft):
        draft.LAYERS = m32.LAYERS
        draft.HIDDEN = m32.HIDDEN
        draft.KV_LEN = m32.KV_LEN
        draft.KV_DIM = m32.KV_DIM
        draft.BF16 = m32.BF16
        return draft

    def actual_throughput(config):
        returned = sum(
            len(value["speculative"]["token_ids"])
            for value in config["prompts"].values()
        )
        elapsed = sum(
            cycle["cycle_ms"]
            for value in config["prompts"].values()
            for cycle in value["speculative"]["cycles"]
        )
        return {
            "returned_non_eos_tokens": returned,
            "cycle_elapsed_ms": elapsed,
            "tokens_per_second": (
                returned / (elapsed / 1000.0) if elapsed else 0.0
            ),
        }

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
    baseline_saved = False
    try:
        draft = configure_draft(m32.Qwen7B())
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
            draft._m41c_profile is None
        )
        baseline_payload["resident_metrics"] = runtime.system_metrics()
        save_phase("baseline", baseline_payload)
        baseline_saved = True
    except Exception as exc:
        baseline_payload["correctness"] = {
            "status": "failed",
            "pass": False,
            "error": repr(exc),
        }
        save_phase("baseline", baseline_payload)
        baseline_saved = True
        raise
    finally:
        baseline_payload["cleanup"] = cleanup_phase(None, draft)
        baseline_payload["cleanup_pass"] = (
            baseline_payload["cleanup"]["cmm_mib"] == 18
        )
        save_phase("baseline_cleanup", {
            "phase": "original_M32_baseline_profile",
            "cleanup": baseline_payload["cleanup"],
            "cleanup_pass": baseline_payload["cleanup_pass"],
        })
        if not baseline_saved:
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
    control_saved = False
    try:
        target, draft = load_pair()
        baselines = target_baselines(target)
        control = m40.run_configuration(
            "M40_AB_control", True, True, target, draft, m35,
            helper, target.tokenizer, target.valid_ids, draft.valid_ids,
            baselines,
        )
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
        control["throughput_actual_returned"] = actual_throughput(control)
        control_payload["result"] = control
        save_phase("control", control_payload)
        control_saved = True
    except Exception as exc:
        control_payload["correctness"] = {
            "status": "failed",
            "pass": False,
            "error": repr(exc),
        }
        save_phase("control", control_payload)
        control_saved = True
        raise
    finally:
        control_payload["cleanup"] = cleanup_phase(target, draft)
        control_payload["cleanup_pass"] = (
            control_payload["cleanup"]["cmm_mib"] == 18
        )
        save_phase("control_cleanup", {
            "phase": "matched_M40_AB_control",
            "cleanup": control_payload["cleanup"],
            "cleanup_pass": control_payload["cleanup_pass"],
        })
        if not control_saved:
            save_phase("control", control_payload)
        target = draft = None

    if not control_payload["cleanup_pass"]:
        raise RuntimeError(
            f"M41C control cleanup failed: {control_payload['cleanup']}"
        )
    if not control_payload["correctness"]["pass"]:
        raise RuntimeError("M41C M40 control correctness failed")

    m40.rollback_draft = (
        lambda draft, cycle_start, accepted, proposal_count, correction:
        rollback_no_clear(
            draft, cycle_start, accepted, proposal_count, correction
        )
    )
    b_payload = dict(metadata)
    b_payload["phase"] = "B_nozero_rollback"
    b_payload["correctness"] = {"status": "running", "pass": False}
    candidate = reference = None
    validation_saved = False
    try:
        candidate = configure_draft(m32.Qwen7B())
        reference = configure_draft(m32.Qwen7B())
        candidate.load()
        reference.load()
        ids = prompt_ids(
            candidate.tokenizer, m40.PROMPTS["add_numbers"]
        )
        validation = validate_nonzero_rollback(
            m40, candidate, reference, ids, candidate.valid_ids, m32
        )
        b_payload["rollback_validation"] = validation
        if not validation["pass"]:
            raise RuntimeError(
                f"M41C rollback validation failed: {validation}"
            )
        b_payload["correctness"] = {
            "status": "rollback_passed",
            "pass": True,
            "finite_logits": True,
        }
        save_phase("b_validation", b_payload)
        validation_saved = True
    except Exception as exc:
        b_payload["correctness"] = {
            "status": "failed",
            "pass": False,
            "error": repr(exc),
        }
        save_phase("b_validation", b_payload)
        validation_saved = True
        raise
    finally:
        if candidate is not None:
            candidate.close()
        if reference is not None:
            reference.close()
        gc.collect()
        validation_cleanup = runtime.system_metrics()
        b_payload["validation_cleanup"] = {
            "after_both_drafts": validation_cleanup,
            "pass": validation_cleanup["cmm_mib"] == 18,
        }
        save_phase("b_validation_cleanup", {
            "phase": "B_nozero_rollback_validation",
            "cleanup": b_payload["validation_cleanup"],
        })
        if not validation_saved:
            save_phase("b_validation", b_payload)
        candidate = reference = None

    if not b_payload["validation_cleanup"]["pass"]:
        raise RuntimeError(
            "M41C rollback validation cleanup failed: "
            f"{b_payload['validation_cleanup']}"
        )

    target = draft = None
    measurement_saved = False
    try:
        target, draft = load_pair()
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
        save_phase("b", b_payload)
        measurement_saved = True
    except Exception as exc:
        b_payload["correctness"] = {
            "status": "failed",
            "pass": False,
            "error": repr(exc),
        }
        save_phase("b", b_payload)
        measurement_saved = True
        raise
    finally:
        b_payload["cleanup"] = cleanup_phase(target, draft)
        b_payload["cleanup_pass"] = (
            b_payload["cleanup"]["cmm_mib"] == 18
        )
        save_phase("b_cleanup", {
            "phase": "B_nozero_rollback",
            "cleanup": b_payload["cleanup"],
            "cleanup_pass": b_payload["cleanup_pass"],
        })
        if not measurement_saved:
            save_phase("b", b_payload)
        target = draft = None

    if not b_payload["cleanup_pass"]:
        raise RuntimeError(f"M41C B cleanup failed: {b_payload['cleanup']}")
    if not b_payload["correctness"]["pass"]:
        raise RuntimeError("M41C B correctness failed")

    result = {
        **metadata,
        "phases": {
            "baseline": str(OUT / "m41c_baseline_results.json"),
            "control": str(OUT / "m41c_control_results.json"),
            "b": str(OUT / "m41c_b_results.json"),
        },
        "cleanup": runtime.system_metrics(),
    }
    (OUT / "m41c_results.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))
    runtime._axclrt._finalize_axclrt()
    atexit.unregister(runtime._axclrt._finalize_axclrt)
    runtime._axclrt._all_model_instances.clear()
    gc.collect()


if __name__ == "__main__":
    main()
