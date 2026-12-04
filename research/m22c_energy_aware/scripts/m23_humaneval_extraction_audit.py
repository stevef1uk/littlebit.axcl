"""Compare raw and deterministic formatting-normalized HumanEval scoring."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from m23_score_humaneval import run_case


def normalize(completion: str) -> str:
    # Treat markdown fences and trailing assistant prose as transport
    # formatting. Do not edit Python tokens or repair generated code.
    return completion.split("```", 1)[0].split("````", 1)[0].rstrip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--bf16", type=Path, required=True)
    parser.add_argument("--littlebit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tasks = {
        row["task_id"]: row
        for row in (json.loads(line) for line in gzip.open(args.dataset, "rt"))
    }

    def load(path: Path) -> dict:
        return {
            row["task_id"]: row
            for row in (json.loads(line) for line in path.read_text().splitlines())
            if row
        }

    bf16, littlebit = load(args.bf16), load(args.littlebit)
    records = []
    for task_id in sorted(set(bf16) & set(littlebit)):
        task = tasks[task_id]
        result = {"task_id": task_id}
        for name, rows in (("bf16", bf16), ("littlebit_v1", littlebit)):
            raw = run_case(rows[task_id]["completion"], task["prompt"], task["test"], 5.0)
            normalized_completion = normalize(rows[task_id]["completion"])
            normalized = run_case(
                normalized_completion, task["prompt"], task["test"], 5.0
            )
            result[name] = {
                "raw": raw,
                "normalized": normalized,
                "changed_by_format_normalization": raw["status"] != normalized["status"],
                "had_markdown_fence": "```" in rows[task_id]["completion"],
                "raw_length": len(rows[task_id]["completion"]),
                "normalized_length": len(normalized_completion),
            }
        records.append(result)

    summary = {}
    for name in ("bf16", "littlebit_v1"):
        summary[name] = {}
        for form in ("raw", "normalized"):
            counts = {}
            for row in records:
                status = row[name][form]["status"]
                counts[status] = counts.get(status, 0) + 1
            summary[name][form] = counts
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "schema": "m23_humaneval_extraction_audit_v1",
        "normalization": "truncate at first markdown fence; no Python token edits",
        "summary": summary,
        "records": records,
    }, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
