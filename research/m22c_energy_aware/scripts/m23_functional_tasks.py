"""Run the small independent M23 coding-task screen for one configuration."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
ADAPTER = ROOT / "research/m22c_energy_aware/scripts/m22d_selective_restoration_adapter.py"
MODEL = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"

TASKS = {
    "addition": (
        "Write a Python function add_numbers(a, b) that returns their sum. "
        "Output only code.",
        "add_numbers",
        "assert add_numbers(2, 3) == 5\nassert add_numbers(-4, 9) == 5",
    ),
    "binary_search": (
        "Write a Python function binary_search(arr, target) that returns the "
        "index of target in a sorted list, or -1 if absent. Use O(log n) time. "
        "Output only code.",
        "binary_search",
        "assert binary_search([1, 3, 5, 7], 5) == 2\n"
        "assert binary_search([1, 3, 5, 7], 4) == -1",
    ),
    "palindrome": (
        "Write a Python function is_palindrome(s) that ignores case and "
        "non-alphanumeric characters. Output only code.",
        "is_palindrome",
        "assert is_palindrome('A man, a plan, a canal: Panama')\n"
        "assert not is_palindrome('hello')",
    ),
    "factorial": (
        "Fix this Python function so it correctly calculates factorial for "
        "non-negative integers:\n"
        "def factorial(n):\n    result = 0\n    for i in range(1, n):\n"
        "        result *= i\n    return result\nOutput only the corrected function.",
        "factorial",
        "assert factorial(0) == 1\nassert factorial(5) == 120",
    ),
    "lru_cache": (
        "Implement an LRUCache class in Python with get(key) and put(key, "
        "value), both O(1). Return -1 for missing keys. Output only code.",
        "LRUCache",
        "c = LRUCache(2)\n"
        "c.put(1, 1)\nc.put(2, 2)\nassert c.get(1) == 1\n"
        "c.put(3, 3)\nassert c.get(2) == -1",
    ),
}


def adapter_module():
    spec = importlib.util.spec_from_file_location("m23_functional_adapter", ADAPTER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def extract(text: str) -> str:
    fenced = re.search(r"```(?:python|py)?\s*(.*?)```", text, re.DOTALL | re.I)
    if fenced:
        return fenced.group(1).strip()
    return text.strip()


def score(code: str, symbol: str, tests: str) -> dict:
    namespace = {}
    try:
        exec(compile(code, "<generated>", "exec"), namespace, namespace)
        if symbol not in namespace:
            return {"status": "missing_symbol"}
        exec(compile(tests, "<tests>", "exec"), namespace, namespace)
        return {"status": "pass"}
    except SyntaxError as exc:
        return {"status": "malformed", "error": str(exc)}
    except Exception as exc:
        return {"status": "fail", "error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configuration", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    adapter = adapter_module()
    start = time.monotonic()
    if args.configuration == "original_bf16":
        model = adapter.build_original()
    elif args.configuration == "fully_compressed_v1":
        model = adapter.build(frozenset())
    else:
        groups = {
            "int4_42_47": frozenset(range(42, 48)),
            "int4_12_23_36_47": frozenset(range(12, 24)) | frozenset(range(36, 48)),
            "int4_12_47": frozenset(range(12, 48)),
            "int4_all": frozenset(range(48)),
        }
        restored = groups[args.configuration]
        model = adapter.build(restored, dense_int4_layers=restored)
    model.eval()
    parameter = next(parameter for parameter in model.parameters() if not parameter.is_meta)
    rows = []
    with torch.inference_mode():
        for name, (prompt, symbol, tests) in TASKS.items():
            messages = [
                {"role": "system", "content": "You are a Python coding assistant."},
                {"role": "user", "content": prompt},
            ]
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(rendered, return_tensors="pt")
            input_device = parameter.device
            ids = inputs.input_ids.to(input_device)
            mask = inputs.attention_mask.to(input_device)
            task_start = time.monotonic()
            generated = model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
            text = tokenizer.decode(
                generated[0, ids.shape[1]:].detach().cpu(), skip_special_tokens=True
            )
            code = extract(text)
            rows.append({
                "task": name,
                "raw_generation": text,
                "extracted_code": code,
                "score": score(code, symbol, tests),
                "elapsed_seconds": time.monotonic() - task_start,
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "schema": "m23_functional_coding_tasks_v1",
        "configuration": args.configuration,
        "elapsed_seconds": time.monotonic() - start,
        "peak_rss_mib": __import__("resource").getrusage(
            __import__("resource").RUSAGE_SELF
        ).ru_maxrss / 1024.0,
        "peak_vram_allocated_mib": (
            torch.cuda.max_memory_allocated() / 2**20
            if torch.cuda.is_available() else None
        ),
        "results": rows,
    }, indent=2))
    print(args.output)


if __name__ == "__main__":
    main()
