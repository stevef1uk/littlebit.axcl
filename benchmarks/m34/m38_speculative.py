import atexit
import gc
import hashlib
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks/m34"
PROMPTS = {
    "add_numbers": (
        "Write a Python function add_numbers(a, b) that returns their sum. "
        "Output only code."
    ),
    "task_manager": (
        "Write a complete Python module for a small in-memory task manager. "
        "Include a Task dataclass with id, title, description, priority, "
        "completed and tags fields; a TaskManager class with methods to add, "
        "remove, update, complete, search, filter and sort tasks; validation "
        "for duplicate IDs and invalid priorities; JSON serialization and "
        "deserialization; and a short demonstration in a main block. "
        "Output only executable Python code with clear type hints and docstrings. "
        "Implement every method fully rather than using placeholders."
    ),
    "csv_parser": (
        "Write a complete Python function parse_csv_rows(text) that parses CSV "
        "text with a header row, quoted fields, escaped quotes, blank lines, "
        "and returns a list of dictionaries. Include validation and a short "
        "example. Output only executable code."
    ),
}
MAX_NEW_TOKENS = 80
WIDTH = 4
DRAFT_COUNT = 3
CAPACITY = 512
HIDDEN = 3584
KV_DIM = 512
BF16_SIZE = 2
STOP_IDS = {151643, 151645}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def greedy(logits, valid_ids):
    return int(valid_ids[np.argmax(logits[valid_ids])])


def prompt_text(tokenizer, prompt):
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "You are a Python coding assistant."},
            {"role": "user", "content": prompt},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def stats(values):
    values = [float(value) for value in values]
    return {
        "mean_ms": statistics.fmean(values) if values else None,
        "median_ms": float(np.median(values)) if values else None,
        "p95_ms": (
            float(np.percentile(values, 95)) if values else None
        ),
        "samples": values,
    }


def copy_device(group, destination, source, size, operation):
    group.check(
        group.axcl.axclrt_lib.axclrtMemcpy(
            destination,
            source,
            size,
            group.axcl.axclrt_lib.AXCL_MEMCPY_DEVICE_TO_DEVICE,
        ),
        operation,
    )


def output_ptr(group, name):
    index = group.output_names.index(name)
    ptr = group.ffi.new("void **")
    size = group.ffi.new("uint64_t *")
    group.check(
        group.axcl.axclrt_lib.axclrtEngineGetOutputBufferByIndex(
            group.io[0], index, ptr, size
        ),
        f"Get group output {name}",
    )
    return ptr[0], int(size[0])


def target_input_ptr(target_layer, name):
    return target_layer.input_ptr(name)


def bind_hidden_chain(groups):
    for previous, current in zip(groups, groups[1:]):
        source, source_size = output_ptr(previous, "output")
        input_index = current.input_names.index("input")
        expected = current.input_meta[input_index]
        expected_size = int(np.prod(expected.shape)) * expected.dtype.itemsize
        if source_size < expected_size:
            raise RuntimeError("Hidden chain buffer is too small")
        current.check(
            current.axcl.axclrt_lib.axclrtEngineSetInputBufferByIndex(
                current.io[0], input_index, source, source_size
            ),
            "Bind hidden chain",
        )


def setup_groups(groups, prefix, model):
    positions = np.arange(prefix, prefix + WIDTH, dtype=np.uint32)
    mask = np.full(
        (1, WIDTH, CAPACITY + WIDTH), -65536, dtype=model.BF16
    )
    for row in range(WIDTH):
        mask[0, row, :prefix] = 0
        mask[0, row, CAPACITY:CAPACITY + row + 1] = 0
    zeros = np.zeros((1, CAPACITY, KV_DIM), dtype=model.BF16)
    for group in groups:
        group.upload("indices", positions.reshape(1, WIDTH))
        group.upload("mask", mask)
        group.upload("K_cache", zeros)
        group.upload("V_cache", zeros)


def update_group_positions(groups, prefix, model):
    positions = np.arange(prefix, prefix + WIDTH, dtype=np.uint32)
    mask = np.full(
        (1, WIDTH, CAPACITY + WIDTH), -65536, dtype=model.BF16
    )
    for row in range(WIDTH):
        mask[0, row, :prefix] = 0
        mask[0, row, CAPACITY:CAPACITY + row + 1] = 0
    for group in groups:
        group.upload("indices", positions.reshape(1, WIDTH))
        group.upload("mask", mask)


def commit_slots(target, groups, prefix, count):
    started = time.perf_counter()
    bytes_per_token = KV_DIM * BF16_SIZE
    for layer, group in enumerate(groups):
        source_k, source_k_size = output_ptr(group, "K_cache_out")
        source_v, source_v_size = output_ptr(group, "V_cache_out")
        destination_k, destination_k_size = target_input_ptr(
            target.npu[layer], "K_cache"
        )
        destination_v, destination_v_size = target_input_ptr(
            target.npu[layer], "V_cache"
        )
        for position in range(count):
            source_offset = position * bytes_per_token
            destination_offset = (prefix + position) * bytes_per_token
            if (
                source_offset + bytes_per_token > source_k_size
                or source_offset + bytes_per_token > source_v_size
                or destination_offset + bytes_per_token > destination_k_size
                or destination_offset + bytes_per_token > destination_v_size
            ):
                raise RuntimeError("Cache commit bounds failure")
            copy_device(
                group,
                group.ffi.cast("char *", destination_k)
                + destination_offset,
                group.ffi.cast("char *", source_k) + source_offset,
                bytes_per_token,
                "Commit target K cache",
            )
            copy_device(
                group,
                group.ffi.cast("char *", destination_v)
                + destination_offset,
                group.ffi.cast("char *", source_v) + source_offset,
                bytes_per_token,
                "Commit target V cache",
            )
    return (time.perf_counter() - started) * 1000.0


def verify(target, groups, m35, prefix, candidates, model):
    started = time.perf_counter()
    update_started = time.perf_counter()
    update_group_positions(groups, prefix, model)
    update_ms = (time.perf_counter() - update_started) * 1000.0
    hidden = model.embed(candidates).reshape(1, WIDTH, HIDDEN)
    cache_ms = 0.0
    h2d_ms = 0.0
    npu_ms = 0.0
    d2h_ms = 0.0
    outputs = []
    for layer in range(model.LAYERS):
        cache_started = time.perf_counter()
        m35.prepare_persistent_kv(
            groups[layer], model.npu[layer], prefix, model
        )
        cache_ms += (time.perf_counter() - cache_started) * 1000.0
        if layer == 0:
            transfer_started = time.perf_counter()
            groups[layer].upload("input", np.ascontiguousarray(hidden))
            h2d_ms += (time.perf_counter() - transfer_started) * 1000.0
        execute_started = time.perf_counter()
        groups[layer].execute()
        npu_ms += (time.perf_counter() - execute_started) * 1000.0
        layer_out = {}
        if layer == model.LAYERS - 1:
            transfer_started = time.perf_counter()
            m35.download_into(
                groups[layer], "output", hidden
            )
            d2h_ms += (time.perf_counter() - transfer_started) * 1000.0
            layer_out["hidden"] = hidden
        outputs.append(layer_out)
    head_logits = []
    head_ms = 0.0
    for position in range(WIDTH):
        head_started = time.perf_counter()
        head_logits.append(model.head_run(
            np.asarray(hidden[0, position], dtype=model.BF16)
        ))
        head_ms += (time.perf_counter() - head_started) * 1000.0
    wall_ms = (time.perf_counter() - started) * 1000.0
    return {
        "head_logits": head_logits,
        "verification_ms": wall_ms,
        "cache_management_ms": cache_ms + update_ms,
        "group_setup_ms": update_ms,
        "device_to_device_kv_ms": cache_ms,
        "host_to_device_ms": h2d_ms,
        "npu_execution_ms": npu_ms,
        "device_to_host_ms": d2h_ms,
        "vocabulary_head_ms": head_ms,
    }


def target_greedy(target, prompt_ids, valid_ids, limit):
    target.reset()
    started = time.perf_counter()
    logits = target.prefill(prompt_ids)
    prefill_ms = (time.perf_counter() - started) * 1000.0
    token_ids = []
    decode_ms = []
    for _ in range(limit):
        token = greedy(logits, valid_ids)
        if token in STOP_IDS:
            break
        token_ids.append(token)
        if len(token_ids) >= limit:
            break
        decode_started = time.perf_counter()
        logits = target.decode(token)
        decode_ms.append((time.perf_counter() - decode_started) * 1000.0)
    return {
        "token_ids": token_ids,
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "elapsed_ms": prefill_ms + sum(decode_ms),
    }


def draft_replay(draft, ids):
    draft.reset()
    if not ids:
        raise RuntimeError("Draft replay requires a prompt")
    split = min(len(ids), 128)
    logits = draft.prefill(ids[:split])
    for token in ids[split:]:
        logits = draft.decode(int(token))
    return logits


def clear_draft_slots(draft, start, count):
    if count <= 0:
        return
    bytes_per_token = m32.KV_DIM * np.dtype(m32.BF16).itemsize
    zeros = np.zeros((1, count, m32.KV_DIM), dtype=m32.BF16)
    for layer in range(m32.LAYERS):
        for name in ("K_cache", "V_cache"):
            pointer, size = draft.npu[layer].input_ptr(name)
            offset = start * bytes_per_token
            if offset + zeros.nbytes > size:
                raise RuntimeError("Draft rollback bounds failure")
            draft.npu[layer].check(
                draft.npu[layer].lib.axclrtMemcpy(
                    draft.npu[layer].ffi.cast("char *", pointer) + offset,
                    draft.npu[layer].ffi.cast(
                        "void *", zeros.ctypes.data
                    ),
                    zeros.nbytes,
                    draft.npu[layer].lib.AXCL_MEMCPY_HOST_TO_DEVICE,
                ),
                "Clear rejected draft KV suffix",
            )


def rollback_draft(draft, cycle_start, accepted, proposal_count, correction):
    clear_draft_slots(
        draft,
        cycle_start + accepted,
        proposal_count - accepted,
    )
    draft.position = cycle_start + accepted
    return draft.decode(correction)


def validate_rollback(draft, prompt_ids, draft_valid):
    base = prompt_ids + [
        int(draft_valid[index % len(draft_valid)])
        for index in range(100)
    ]
    scenarios = []
    for accepted in (0, 1, 2):
        draft_logits = draft_replay(draft, base)
        proposals = []
        for _ in range(DRAFT_COUNT):
            token = greedy(draft_logits, draft_valid)
            proposals.append(token)
            draft_logits = draft.decode(token)
        correction = int(draft_valid[(accepted + 17) % len(draft_valid)])
        rollback_logits = rollback_draft(
            draft, len(base), accepted, DRAFT_COUNT, correction
        )
        committed = base + proposals[:accepted] + [correction]
        reference_logits = draft_replay(draft, committed)
        scenarios.append({
            "accepted": accepted,
            "prefix_tokens": len(base),
            "position": draft.position,
            "exact_logits": bool(np.array_equal(
                rollback_logits, reference_logits
            )),
        })
    draft_logits = draft_replay(draft, base)
    committed = list(base)
    repeated = []
    for accepted in (0, 2, 1):
        proposals = []
        for _ in range(DRAFT_COUNT):
            token = greedy(draft_logits, draft_valid)
            proposals.append(token)
            draft_logits = draft.decode(token)
        correction = int(draft_valid[(accepted + 31) % len(draft_valid)])
        rollback_logits = rollback_draft(
            draft, len(committed), accepted, DRAFT_COUNT, correction
        )
        committed.extend(proposals[:accepted])
        committed.append(correction)
        reference_logits = draft_replay(draft, committed)
        repeated.append(bool(np.array_equal(
            rollback_logits, reference_logits
        )))
        draft_logits = reference_logits
    return {
        "positions_0_1_2": scenarios,
        "repeated_rejections_exact": repeated,
        "prefix_exceeds_128": len(base) > 128,
        "pass": (
            all(item["exact_logits"] for item in scenarios)
            and all(repeated)
            and len(base) > 128
        ),
    }


def speculative(
    target, draft, groups, m35, prompt_ids, target_valid, draft_valid,
    model, limit,
):
    target.reset()
    draft_logits = draft_replay(draft, prompt_ids)
    target_logits = target.prefill(prompt_ids)
    generated = []
    cycles = []
    prefix = len(prompt_ids)
    stop = False
    while len(generated) < limit and prefix + WIDTH <= CAPACITY + 1:
        cycle_started = time.perf_counter()
        draft_started = time.perf_counter()
        proposals = []
        for _ in range(DRAFT_COUNT):
            token = greedy(draft_logits, draft_valid)
            proposals.append(token)
            draft_logits = draft.decode(token)
        draft_ms = (time.perf_counter() - draft_started) * 1000.0
        pending_target = greedy(target_logits, target_valid)
        candidates = proposals + [pending_target]
        verification = verify(
            target, groups, m35, prefix, candidates, model
        )
        target_predictions = [
            greedy(logits, target_valid)
            for logits in verification["head_logits"]
        ]
        accepted = 0
        while accepted < DRAFT_COUNT:
            expected = pending_target if accepted == 0 else (
                target_predictions[accepted - 1]
            )
            if proposals[accepted] != expected:
                break
            accepted += 1
            if proposals[accepted - 1] in STOP_IDS:
                stop = True
                break
        correction = None
        correction_ms = 0.0
        commit_ms = commit_slots(target, groups, prefix, accepted)
        target.position = prefix + accepted
        if stop:
            emitted = proposals[:accepted]
            prefix += accepted
        elif accepted < DRAFT_COUNT:
            correction = (
                pending_target if accepted == 0
                else target_predictions[accepted - 1]
            )
            correction_started = time.perf_counter()
            target_logits = target.decode(correction)
            correction_ms = (time.perf_counter() - correction_started) * 1000.0
            emitted = proposals[:accepted]
            if correction not in STOP_IDS:
                emitted.append(correction)
            else:
                stop = True
            prefix += accepted + 1
        else:
            emitted = proposals[:accepted]
            target_logits = verification["head_logits"][DRAFT_COUNT - 1]
            prefix += accepted
        generated.extend(
            token for token in emitted
            if token not in STOP_IDS
        )
        resync_ms = 0.0
        if correction is not None:
            resync_started = time.perf_counter()
            draft_logits = rollback_draft(
                draft,
                prefix - accepted - 1,
                accepted,
                DRAFT_COUNT,
                correction,
            )
            resync_ms = (time.perf_counter() - resync_started) * 1000.0
        cycle_ms = (time.perf_counter() - cycle_started) * 1000.0
        cycles.append({
            "prefix_before": prefix - len(emitted),
            "proposals": proposals,
            "pending_target": pending_target,
            "target_predictions": target_predictions,
            "accepted_draft_tokens": accepted,
            "correction_token": correction,
            "emitted_token_ids": emitted,
            "emitted_tokens": len([
                token for token in emitted if token not in STOP_IDS
            ]),
            "draft_generation_ms": draft_ms,
            "verification_ms": verification["verification_ms"],
            "target_cache_management_ms": (
                verification["cache_management_ms"] + commit_ms
            ),
            "group_setup_ms": verification["group_setup_ms"],
            "device_to_device_kv_ms": verification["device_to_device_kv_ms"],
            "host_to_device_ms": verification["host_to_device_ms"],
            "npu_execution_ms": verification["npu_execution_ms"],
            "device_to_host_ms": verification["device_to_host_ms"],
            "vocabulary_head_ms": verification["vocabulary_head_ms"],
            "cache_commit_ms": commit_ms,
            "target_correction_ms": correction_ms,
            "draft_resynchronisation_ms": resync_ms,
            "cycle_ms": cycle_ms,
        })
        if stop or len(generated) >= limit:
            break
        if prefix + WIDTH > CAPACITY + 1:
            break
    return {"token_ids": generated[:limit], "cycles": cycles}


def main():
    global m32
    m31 = load_module(
        "m38_m31_runtime", ROOT / "runtime/qwen7b_m31_persistent_kv.py"
    )
    m32 = load_module(
        "m38_m32_runtime", ROOT / "runtime/qwen05b_m32_persistent_kv.py"
    )
    m35 = load_module("m38_m35", OUT / "m35_timing.py")
    helper = load_module("m38_helper", OUT / "m34b_layer0.py")
    target = m31.Qwen7B()
    draft = m32.Qwen7B()
    target.LAYERS = m31.LAYERS
    target.KV_LEN = m31.KV_LEN
    target.KV_DIM = m31.KV_DIM
    target.BF16 = m31.BF16
    runtime = helper.load_runtime()
    groups = []
    result = {
        "benchmark": "M38 rollback-based greedy speculative decoding",
        "draft_proposals_per_cycle": DRAFT_COUNT,
        "verification_width": WIDTH,
        "max_new_tokens": MAX_NEW_TOKENS,
        "prompts": {},
        "vocabulary_head_reference": {
            "m36_reported_ms": 27.740,
            "m36_unit": "per call",
            "m36_four_call_total_ms": 4 * 27.740,
        },
    }
    try:
        before = runtime.system_metrics()
        target_load = target.load()
        draft_load = draft.load()
        resident = runtime.system_metrics()
        tokenizer = target.tokenizer
        if tokenizer.get_vocab() != draft.tokenizer.get_vocab():
            raise RuntimeError("Target and draft tokenizers differ")
        target_valid = target.valid_ids
        draft_valid = draft.valid_ids
        validation_prompt = prompt_text(
            tokenizer, PROMPTS["add_numbers"]
        )
        validation_ids = [
            int(x) for x in tokenizer.encode(
                validation_prompt, add_special_tokens=False
            )
        ]
        result["rollback_validation"] = validate_rollback(
            draft, validation_ids, draft_valid
        )
        if not result["rollback_validation"]["pass"]:
            raise RuntimeError(
                f"Draft rollback validation failed: "
                f"{result['rollback_validation']}"
            )
        for prompt_name, prompt in PROMPTS.items():
            text = prompt_text(tokenizer, prompt)
            prompt_ids = [
                int(x) for x in tokenizer.encode(
                    text, add_special_tokens=False
                )
            ]
            if len(prompt_ids) + WIDTH > CAPACITY + 1:
                raise RuntimeError(f"Prompt exceeds M38 capacity: {prompt_name}")
            baseline = target_greedy(
                target, prompt_ids, target_valid, MAX_NEW_TOKENS
            )
            target.reset()
            target.prefill(prompt_ids)
            groups = [
                helper.ExactGroupIO(target.npu[layer].session, WIDTH)
                for layer in range(target.LAYERS)
            ]
            setup_groups(groups, len(prompt_ids), target)
            bind_hidden_chain(groups)
            speculative_result = speculative(
                target, draft, groups, m35, prompt_ids, target_valid,
                draft_valid, target, MAX_NEW_TOKENS
            )
            if speculative_result["token_ids"] != baseline["token_ids"]:
                raise RuntimeError(json.dumps({
                    "prompt": prompt_name,
                    "baseline": baseline["token_ids"],
                    "speculative": speculative_result["token_ids"],
                    "cycles": speculative_result["cycles"],
                }))
            result["prompts"][prompt_name] = {
                "prompt": prompt,
                "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "prompt_token_ids": prompt_ids,
                "baseline": baseline,
                "speculative": speculative_result,
            }
            for group in groups:
                group.close()
            groups.clear()
        all_cycles = [
            cycle
            for prompt in result["prompts"].values()
            for cycle in prompt["speculative"]["cycles"]
        ]
        emitted = [cycle["emitted_tokens"] for cycle in all_cycles]
        result["aggregate"] = {
            "cycles": len(all_cycles),
            "emitted_tokens": sum(emitted),
            "mean_emitted_tokens_per_cycle": (
                statistics.fmean(emitted) if emitted else 0.0
            ),
            "acceptance_distribution": {
                str(count): sum(
                    cycle["accepted_draft_tokens"] == count
                    for cycle in all_cycles
                )
                for count in range(DRAFT_COUNT + 1)
            },
            "draft_tokens_proposed": len(all_cycles) * DRAFT_COUNT,
            "draft_tokens_accepted": sum(
                cycle["accepted_draft_tokens"] for cycle in all_cycles
            ),
            "acceptance_rate": (
                sum(cycle["accepted_draft_tokens"] for cycle in all_cycles)
                / (len(all_cycles) * DRAFT_COUNT)
                if all_cycles else 0.0
            ),
        }
        fields = (
            "cycle_ms", "draft_generation_ms", "verification_ms",
            "target_cache_management_ms", "group_setup_ms",
            "device_to_device_kv_ms", "host_to_device_ms",
            "npu_execution_ms", "device_to_host_ms",
            "vocabulary_head_ms", "cache_commit_ms",
            "target_correction_ms", "draft_resynchronisation_ms",
        )
        result["latency"] = {
            field: stats([cycle[field] for cycle in all_cycles])
            for field in fields
        }
        result["throughput"] = {
            "decode_only_tokens_per_second": (
                result["aggregate"]["emitted_tokens"]
                / (sum(cycle["cycle_ms"] for cycle in all_cycles) / 1000.0)
                if all_cycles else 0.0
            ),
            "including_prompt_prefill_tokens_per_second": None,
        }
        result["resident_metrics"] = {
            "before": before,
            "target_load_trace": target_load,
            "draft_load_trace": draft_load,
            "resident": resident,
        }
    finally:
        for group in groups:
            group.close()
        try:
            draft.close()
        finally:
            target.close()
        result["cleanup"] = runtime.system_metrics()
        runtime._axclrt._finalize_axclrt()
        atexit.unregister(runtime._axclrt._finalize_axclrt)
        runtime._axclrt._all_model_instances.clear()
        gc.collect()
    (OUT / "m38_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
