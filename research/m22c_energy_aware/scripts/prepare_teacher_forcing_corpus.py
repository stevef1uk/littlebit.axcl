"""Create deterministic teacher-forcing prompts and token IDs.

Tokenizer loading is the only external dependency. No model is loaded and no
HumanEval script is imported. The output is fresh-only and records tokenizer
identity plus prompt hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from guards import fresh_output, guard

PROMPTS = (
    ("Write a Python function add_numbers(a, b) that returns their sum.",
     "def add_numbers(a, b):\n    return a + b\n"),
    ("Write a Python function binary_search(items, target) returning the index or -1.",
     "def binary_search(items, target):\n    lo, hi = 0, len(items) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if items[mid] == target:\n            return mid\n        if items[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n"),
    ("Write a Python function is_palindrome(text) that ignores case and spaces.",
     "def is_palindrome(text):\n    cleaned = ''.join(c.lower() for c in text if c.isalnum())\n    return cleaned == cleaned[::-1]\n"),
    ("Implement an LRU cache class with get and put methods.",
     "from collections import OrderedDict\n\nclass LRUCache:\n    def __init__(self, capacity):\n        self.capacity = capacity\n        self.data = OrderedDict()\n"),
    ("Fix this factorial function so factorial(0) returns 1.",
     "def factorial(n):\n    result = 1\n    for i in range(1, n + 1):\n        result *= i\n    return result\n"),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()
    guard(args, min_mem_gib=1.0)
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit("transformers is required in the existing environment") from exc
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    tokenizer_hashes = {}
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        path = args.tokenizer / name
        if path.is_file():
            tokenizer_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = []
    for index, (prompt, continuation) in enumerate(PROMPTS):
        combined = prompt + "\n\n" + continuation
        encoded = tokenizer(combined, truncation=True, max_length=args.max_length,
                            return_tensors="pt")
        ids = encoded["input_ids"][0].tolist()
        prompt_ids = tokenizer(prompt + "\n\n", add_special_tokens=True)["input_ids"]
        rows.append({
            "index": index,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "continuation_sha256": hashlib.sha256(continuation.encode()).hexdigest(),
            "input_ids": ids,
            "attention_mask": encoded["attention_mask"][0].tolist(),
            "prompt_token_count": min(len(prompt_ids), len(ids)),
            "continuation_token_start": min(len(prompt_ids), len(ids)),
            "sequence_token_count": len(ids),
            "sequence_sha256": hashlib.sha256(
                json.dumps(ids, separators=(",", ":")).encode()
            ).hexdigest(),
            "prompt": prompt,
            "continuation": continuation,
        })
    out = fresh_output("teacher_forcing_corpus_v3.json")
    out.write_text(json.dumps({
        "schema": "m22d_teacher_forcing_corpus_v2",
        "tokenizer": str(args.tokenizer),
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_file_sha256": tokenizer_hashes,
        "max_length": args.max_length,
        "rows": rows,
    }, indent=2))
    print(out)


if __name__ == "__main__":
    main()
