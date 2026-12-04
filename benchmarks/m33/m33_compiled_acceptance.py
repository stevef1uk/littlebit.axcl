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
OUT = ROOT / "benchmarks/m33"
OUT.mkdir(parents=True, exist_ok=True)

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
STOP_IDS = {151643, 151645}
M28_VERIFICATION_MS = {
    4: 5.797362,
    128: 5.871902,
    512: 6.094603,
}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def prompt_text(tokenizer, prompt):
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "You are a Python coding assistant."},
            {"role": "user", "content": prompt},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def greedy(logits, valid_ids):
    return int(valid_ids[np.argmax(logits[valid_ids])])


def install_head_timer(model):
    original = model.head_run
    samples = []

    def timed(hidden):
        started = time.perf_counter()
        result = original(hidden)
        samples.append(time.perf_counter() - started)
        return result

    model.head_run = timed
    return samples


def target_sequence(model, prompt_ids):
    model.reset()
    started = time.perf_counter()
    prefill_started = time.perf_counter()
    logits = model.prefill(prompt_ids)
    prefill_seconds = time.perf_counter() - prefill_started
    rows = []
    decode_seconds = []
    first_token_seconds = None
    for position in range(MAX_NEW_TOKENS):
        token = greedy(logits, model.valid_ids)
        if first_token_seconds is None:
            first_token_seconds = time.perf_counter() - started
        eos = token in STOP_IDS
        row = {
            "position": position,
            "target_token": token,
            "target_eos": eos,
        }
        rows.append(row)
        if eos:
            break
        if position + 1 >= MAX_NEW_TOKENS:
            break
        decode_started = time.perf_counter()
        logits = model.decode(token)
        decode_seconds.append(time.perf_counter() - decode_started)
    return {
        "rows": rows,
        "prefill_seconds": prefill_seconds,
        "time_to_first_token_seconds": first_token_seconds,
        "decode_seconds": decode_seconds,
    }


def draft_teacher_force(model, prompt_ids, target_rows):
    model.reset()
    prefill_started = time.perf_counter()
    logits = model.prefill(prompt_ids)
    prefill_seconds = time.perf_counter() - prefill_started
    decode_seconds = []
    for row in target_rows:
        row["draft_token"] = greedy(logits, model.valid_ids)
        row["agreement"] = row["draft_token"] == row["target_token"]
        row["draft_eos"] = row["draft_token"] in STOP_IDS
        if row["target_eos"]:
            break
        decode_started = time.perf_counter()
        logits = model.decode(row["target_token"])
        decode_seconds.append(time.perf_counter() - decode_started)
    return {
        "prefill_seconds": prefill_seconds,
        "decode_seconds": decode_seconds,
    }


def simulate(rows, candidate_count):
    target = [row["target_token"] for row in rows]
    draft = [row["draft_token"] for row in rows]
    position = 0
    cycles = []
    while position < len(target):
        candidate_end = min(position + candidate_count, len(target))
        candidate = draft[position:candidate_end]
        accepted = 0
        while accepted < len(candidate):
            if candidate[accepted] != target[position + accepted]:
                break
            accepted += 1
            if target[position + accepted - 1] in STOP_IDS:
                break
        correction = accepted < len(candidate)
        bonus = False
        if correction:
            emitted_positions = accepted + 1
        elif position + accepted < len(target):
            bonus = not (
                accepted and target[position + accepted - 1] in STOP_IDS
            )
            emitted_positions = accepted + int(bonus)
        else:
            emitted_positions = accepted
        emitted_positions = max(emitted_positions, 1)
        emitted = target[position:position + emitted_positions]
        cycles.append({
            "start_position": position,
            "candidate_count": len(candidate),
            "accepted": accepted,
            "correction": correction,
            "bonus": bonus,
            "emitted_token_ids": emitted,
            "emitted_tokens": len(emitted),
            "emitted_non_eos_tokens": sum(
                token not in STOP_IDS for token in emitted
            ),
        })
        position += emitted_positions
    candidate_tokens = sum(c["candidate_count"] for c in cycles)
    accepted_tokens = sum(c["accepted"] for c in cycles)
    emitted_tokens = sum(c["emitted_tokens"] for c in cycles)
    emitted_non_eos = sum(c["emitted_non_eos_tokens"] for c in cycles)
    return {
        "candidate_count": candidate_count,
        "cycles": len(cycles),
        "candidate_tokens": candidate_tokens,
        "accepted_tokens": accepted_tokens,
        "acceptance_rate": (
            accepted_tokens / candidate_tokens if candidate_tokens else None
        ),
        "mean_consecutive_accepted": (
            accepted_tokens / len(cycles) if cycles else None
        ),
        "mean_emitted_tokens_per_cycle": (
            emitted_tokens / len(cycles) if cycles else None
        ),
        "mean_emitted_non_eos_tokens_per_cycle": (
            emitted_non_eos / len(cycles) if cycles else None
        ),
        "correction_cycles": sum(c["correction"] for c in cycles),
        "bonus_cycles": sum(c["bonus"] for c in cycles),
        "cycles_detail": cycles,
    }


def mean(values):
    return statistics.fmean(values) if values else None


def percentile(values, p):
    return float(np.percentile(values, p)) if values else None


def report_text(result):
    combined = result["resident_metrics"]["combined_cmm_mib"]
    lines = [
        "# M33 Compiled Draft/Target Acceptance",
        "",
        "Both compiled models were resident simultaneously on the AX8850.",
        "",
        f"- Combined CMM: **{combined} MiB**.",
        f"- Target decode latency: **{result['latency']['target_decode_mean_ms']:.3f} ms/token** "
        f"({1 / result['latency']['target_decode_mean_seconds']:.3f} tok/s).",
        f"- Draft teacher-forcing latency: **{result['latency']['draft_decode_mean_ms']:.3f} ms/token** "
        f"({1 / result['latency']['draft_decode_mean_seconds']:.3f} tok/s).",
        f"- Top-1 agreement: **{result['aggregate']['top1_agreement']:.2%}** "
        f"({result['aggregate']['matching_tokens']}/{result['aggregate']['target_tokens']} tokens).",
        "",
        "| Candidates | Acceptance | Emitted tokens/cycle | Projected tok/s* |",
        "|---:|---:|---:|---:|",
    ]
    for item in result["aggregate"]["speculative"]:
        lines.append(
            f"| {item['candidate_count']} | {item['acceptance_rate']:.2%} | "
            f"{item['mean_emitted_non_eos_tokens_per_cycle']:.3f} | "
            f"{item['projected_tokens_per_second']:.3f} |"
        )
    lines += [
        "",
        "*Projection only: it combines measured draft/head timing with the "
        "existing M28 capacity-4 verification timing. Cache management and "
        "draft resynchronisation costs are unknown and excluded.*",
        "",
        "## Decision",
        "",
        f"**8 tok/s: {'GO' if result['decision']['projected_at_8_tps'] else 'NO-GO'}; "
        f"10 tok/s: {'GO' if result['decision']['projected_at_10_tps'] else 'NO-GO'}.** "
        "This is not measured speculative execution; no speculative runtime was implemented.",
        "",
        "The measured standalone target reference was 4.270 tok/s. "
        "Combined residency and acceptance are measured; projected throughput "
        "must not be treated as achieved performance.",
    ]
    return "\n".join(lines) + "\n"


def main():
    m31 = load_module(
        "m33_m31_runtime",
        ROOT / "runtime/qwen7b_m31_persistent_kv.py",
    )
    m32 = load_module(
        "m33_m32_runtime",
        ROOT / "runtime/qwen05b_m32_persistent_kv.py",
    )
    target = m31.Qwen7B()
    draft = m32.Qwen7B()
    target_head = install_head_timer(target)
    draft_head = install_head_timer(draft)
    result = {
        "benchmark": "M33 compiled draft/target acceptance",
        "max_new_tokens": MAX_NEW_TOKENS,
        "candidate_counts": [1, 2, 3],
        "prompts": {},
        "resident_metrics": {},
        "latency": {},
        "aggregate": {},
        "projection_inputs": {
            "m28_verification_ms": M28_VERIFICATION_MS,
            "unknowns": [
                "candidate-cache management",
                "draft cache resynchronisation after correction",
                "multi-token target verification integration overhead",
            ],
        },
    }
    try:
        before = m31.system_metrics()
        target_loading_started = time.perf_counter()
        target_load = target.load()
        target_load_seconds = time.perf_counter() - target_loading_started
        after_target = m31.system_metrics()
        draft_loading_started = time.perf_counter()
        draft_load = draft.load()
        draft_load_seconds = time.perf_counter() - draft_loading_started
        combined = m31.system_metrics()
        result["resident_metrics"] = {
            "before": before,
            "after_target": after_target,
            "combined": combined,
            "combined_cmm_mib": combined["cmm_mib"],
            "target_load_seconds": target_load_seconds,
            "draft_load_seconds": draft_load_seconds,
            "target_load_cmm_trace": target_load,
            "draft_load_cmm_trace": draft_load,
        }
        target_vocab = target.tokenizer.get_vocab()
        draft_vocab = draft.tokenizer.get_vocab()
        shared_ids = sorted(
            set(target.valid_ids.tolist()) & set(draft.valid_ids.tolist())
        )
        tokenizer = {
            "target_vocab_size": len(target_vocab),
            "draft_vocab_size": len(draft_vocab),
            "shared_valid_id_count": len(shared_ids),
            "target_only_valid_id_count": len(
                set(target.valid_ids.tolist()) - set(shared_ids)
            ),
            "draft_only_valid_id_count": len(
                set(draft.valid_ids.tolist()) - set(shared_ids)
            ),
            "vocab_mapping_equal": target_vocab == draft_vocab,
        }
        result["tokenizer"] = tokenizer
        if not shared_ids:
            raise RuntimeError("No shared valid token IDs")
        for name, prompt in PROMPTS.items():
            text = prompt_text(target.tokenizer, prompt)
            target_ids = target.tokenizer.encode(
                text, add_special_tokens=False
            )
            draft_ids = draft.tokenizer.encode(
                text, add_special_tokens=False
            )
            if target_ids != draft_ids:
                raise RuntimeError(f"Tokenizer prompt mismatch: {name}")
            target_run = target_sequence(target, target_ids)
            rows = target_run["rows"]
            draft_run = draft_teacher_force(draft, target_ids, rows)
            top1_matches = sum(row["agreement"] for row in rows)
            prompt_result = {
                "prompt": prompt,
                "prompt_text_sha256": __import__("hashlib").sha256(
                    text.encode()
                ).hexdigest(),
                "prompt_token_ids": target_ids,
                "prompt_tokens": len(target_ids),
                "target": {
                    "token_ids": [row["target_token"] for row in rows],
                    "response": target.tokenizer.decode(
                        [row["target_token"] for row in rows
                         if row["target_token"] not in STOP_IDS],
                        skip_special_tokens=True,
                    ),
                    "prefill_seconds": target_run["prefill_seconds"],
                    "time_to_first_token_seconds": target_run[
                        "time_to_first_token_seconds"
                    ],
                    "decode_seconds": target_run["decode_seconds"],
                },
                "draft_teacher_force": {
                    "prefill_seconds": draft_run["prefill_seconds"],
                    "decode_seconds": draft_run["decode_seconds"],
                },
                "per_token": rows,
                "top1_matches": top1_matches,
                "target_tokens": len(rows),
                "eos_seen": bool(rows and rows[-1]["target_eos"]),
            }
            prompt_result["speculative"] = [
                simulate(rows, count) for count in (1, 2, 3)
            ]
            result["prompts"][name] = prompt_result
        all_rows = [
            row
            for prompt in result["prompts"].values()
            for row in prompt["per_token"]
        ]
        target_decode = [
            value
            for prompt in result["prompts"].values()
            for value in prompt["target"]["decode_seconds"]
        ]
        draft_decode = [
            value
            for prompt in result["prompts"].values()
            for value in prompt["draft_teacher_force"]["decode_seconds"]
        ]
        target_head_decode = target_head[1:]
        result["latency"] = {
            "target_decode_mean_seconds": mean(target_decode),
            "target_decode_mean_ms": mean(target_decode) * 1000,
            "target_decode_p95_ms": percentile(target_decode, 95),
            "draft_decode_mean_seconds": mean(draft_decode),
            "draft_decode_mean_ms": mean(draft_decode) * 1000,
            "draft_decode_p95_ms": percentile(draft_decode, 95),
            "target_head_mean_ms": mean(target_head_decode) * 1000,
            "target_head_p95_ms": percentile(target_head_decode, 95) * 1000,
        }
        matching = sum(row["agreement"] for row in all_rows)
        target_tokens = len(all_rows)
        speculative = []
        for count in (1, 2, 3):
            aggregate = {
                "candidate_count": count,
                "cycles": 0,
                "candidate_tokens": 0,
                "accepted_tokens": 0,
                "acceptance_rate": 0.0,
                "mean_consecutive_accepted": 0.0,
                "mean_emitted_non_eos_tokens_per_cycle": 0.0,
                "correction_cycles": 0,
                "bonus_cycles": 0,
            }
            for prompt in result["prompts"].values():
                item = next(
                    x for x in prompt["speculative"]
                    if x["candidate_count"] == count
                )
                for key in (
                    "cycles", "candidate_tokens", "accepted_tokens",
                    "correction_cycles", "bonus_cycles",
                ):
                    aggregate[key] += item[key]
            aggregate["acceptance_rate"] = (
                aggregate["accepted_tokens"] / aggregate["candidate_tokens"]
            )
            aggregate["mean_consecutive_accepted"] = (
                aggregate["accepted_tokens"] / aggregate["cycles"]
            )
            emitted = sum(
                next(
                    x for x in prompt["speculative"]
                    if x["candidate_count"] == count
                )["mean_emitted_non_eos_tokens_per_cycle"]
                * next(
                    x for x in prompt["speculative"]
                    if x["candidate_count"] == count
                )["cycles"]
                for prompt in result["prompts"].values()
            )
            aggregate["mean_emitted_non_eos_tokens_per_cycle"] = (
                emitted / aggregate["cycles"]
            )
            verification_ms = M28_VERIFICATION_MS[4]
            cycle_ms = (
                count * result["latency"]["draft_decode_mean_ms"]
                + verification_ms
                + result["latency"]["target_head_mean_ms"]
            )
            aggregate["projection_cycle_ms_without_unknowns"] = cycle_ms
            aggregate["projected_tokens_per_second"] = (
                aggregate["mean_emitted_non_eos_tokens_per_cycle"]
                / (cycle_ms / 1000)
            )
            speculative.append(aggregate)
        result["aggregate"] = {
            "target_tokens": target_tokens,
            "matching_tokens": matching,
            "top1_agreement": matching / target_tokens,
            "speculative": speculative,
        }
        result["decision"] = {
            "projected_at_8_tps": any(
                x["projected_tokens_per_second"] >= 8
                for x in speculative
            ),
            "projected_at_10_tps": any(
                x["projected_tokens_per_second"] >= 10
                for x in speculative
            ),
        }
    finally:
        try:
            draft.close()
        finally:
            target.close()
        result["shutdown"] = {
            "after_cleanup": m31.system_metrics(),
        }
        m31._axclrt._finalize_axclrt()
        atexit.unregister(m31._axclrt._finalize_axclrt)
        m31._axclrt._all_model_instances.clear()
        gc.collect()
    (OUT / "m33_results.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    (OUT / "M33_REPORT.md").write_text(report_text(result))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
