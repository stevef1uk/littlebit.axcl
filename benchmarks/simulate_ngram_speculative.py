import json
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/qwen_coder_7b_s4_ctx2048"
OUT = ROOT / "benchmarks/qwen7b_ngram_speculative_results.json"
TOKENIZER = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)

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


def prompt_ids(prompt):
    text = TOKENIZER.apply_chat_template(
        [
            {"role": "system", "content": "You are a Python coding assistant."},
            {"role": "user", "content": prompt},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    return TOKENIZER.encode(text, add_special_tokens=False)


def ngram_predictions(history, n):
    context_size = n - 1
    table = {}
    if context_size == 0:
        return {(): history[-1]} if history else {}
    for index in range(len(history) - context_size):
        table[tuple(history[index:index + context_size])] = (
            history[index + context_size]
        )
    return table


def simulate(prompt, target, n, max_candidate):
    prompt = list(prompt)
    target = list(target)
    committed = []
    cycles = []
    position = 0
    while position < len(target):
        available = prompt + committed
        table = ngram_predictions(available, n)
        draft = []
        context = available[:]
        for _ in range(max_candidate):
            key = tuple(context[-(n - 1):]) if n > 1 else ()
            if key not in table:
                break
            token = table[key]
            draft.append(token)
            context.append(token)
        accepted = 0
        while accepted < len(draft) and position + accepted < len(target):
            if draft[accepted] != target[position + accepted]:
                break
            accepted += 1
        correction = (
            accepted < len(draft)
            and position + accepted < len(target)
        )
        emitted = accepted + (1 if correction else 0)
        if emitted == 0:
            emitted = 1
        committed.extend(target[position:position + emitted])
        cycles.append({
            "position": position,
            "candidate_length": len(draft),
            "accepted": accepted,
            "correction": correction,
            "emitted": emitted,
        })
        position += emitted
    candidate_tokens = sum(row["candidate_length"] for row in cycles)
    accepted_tokens = sum(row["accepted"] for row in cycles)
    emitted_tokens = sum(row["emitted"] for row in cycles)
    candidate_cycles = sum(row["candidate_length"] > 0 for row in cycles)
    cycle_count = len(cycles)
    return {
        "n": n,
        "max_candidate": max_candidate,
        "target_tokens": len(target),
        "cycles": cycle_count,
        "candidate_cycles": candidate_cycles,
        "draft_coverage_cycles": (
            candidate_cycles / cycle_count if cycle_count else 0
        ),
        "draft_tokens": candidate_tokens,
        "accepted_tokens": accepted_tokens,
        "accepted_token_coverage": (
            accepted_tokens / emitted_tokens if emitted_tokens else 0
        ),
        "mean_consecutive_accepted_per_cycle": (
            accepted_tokens / cycle_count if cycle_count else 0
        ),
        "mean_emitted_tokens_per_cycle": (
            emitted_tokens / cycle_count if cycle_count else 0
        ),
        "correction_cycles": sum(row["correction"] for row in cycles),
        "max_accepted_per_cycle": max(
            (row["accepted"] for row in cycles), default=0
        ),
        "verification_cycle_budget_ms": {
            "8_tok_s": (
                emitted_tokens / cycle_count / 8 * 1000
                if cycle_count else 0
            ),
            "10_tok_s": (
                emitted_tokens / cycle_count / 10 * 1000
                if cycle_count else 0
            ),
        },
        "cycle_detail": cycles,
    }


def main():
    traces = {
        "add_numbers": json.loads(
            (ROOT / "benchmarks/qwen7b_20261202_193355_r1.json").read_text()
        )["token_ids"],
        "task_manager": TOKENIZER.encode(
            json.loads(
                (ROOT / "benchmarks/qwen7b_decode_profile.json").read_text()
            )["response"],
            add_special_tokens=False,
        ),
        "csv_parser": json.loads(
            (ROOT / "benchmarks/qwen7b_speculative_trace_csv.json").read_text()
        )["token_ids"],
    }
    results = {
        "method": {
            "description": (
                "Causal retrospective n-gram drafting. Each table is built "
                "from prompt tokens and committed output tokens only. "
                "Hypothetical draft tokens are never added to the table."
            ),
            "n_values": [2, 3, 4, 5],
            "max_candidate_values": [3, 7, 15],
        },
        "traces": {
            name: {
                "prompt_tokens": len(prompt_ids(PROMPTS[name])),
                "output_tokens": len(tokens),
            }
            for name, tokens in traces.items()
        },
        "per_prompt": {},
        "aggregate": {},
    }
    all_rows = defaultdict(list)
    for name, tokens in traces.items():
        prompt = prompt_ids(PROMPTS[name])
        results["per_prompt"][name] = []
        for n in [2, 3, 4, 5]:
            for max_candidate in [3, 7, 15]:
                row = simulate(prompt, tokens, n, max_candidate)
                results["per_prompt"][name].append(row)
                all_rows[(n, max_candidate)].append(row)
    for key, rows in all_rows.items():
        n, max_candidate = key
        target = sum(row["target_tokens"] for row in rows)
        cycles = sum(row["cycles"] for row in rows)
        candidate_cycles = sum(row["candidate_cycles"] for row in rows)
        draft_tokens = sum(row["draft_tokens"] for row in rows)
        accepted = sum(row["accepted_tokens"] for row in rows)
        emitted = sum(row["target_tokens"] for row in rows)
        corrections = sum(row["correction_cycles"] for row in rows)
        results["aggregate"][f"n{n}_k{max_candidate}"] = {
            "n": n,
            "max_candidate": max_candidate,
            "target_tokens": target,
            "cycles": cycles,
            "draft_coverage_cycles": candidate_cycles / cycles,
            "draft_tokens": draft_tokens,
            "accepted_tokens": accepted,
            "accepted_token_coverage": accepted / emitted,
            "mean_consecutive_accepted_per_cycle": accepted / cycles,
            "mean_emitted_tokens_per_cycle": emitted / cycles,
            "correction_cycles": corrections,
            "verification_cycle_budget_ms": {
                "8_tok_s": emitted / cycles / 8 * 1000,
                "10_tok_s": emitted / cycles / 10 * 1000,
            },
        }
    OUT.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results["aggregate"], indent=2))


if __name__ == "__main__":
    main()
