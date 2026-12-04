"""Score preserved HumanEval generations without modifying source artifacts."""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def run_case(candidate: str, prompt: str, tests: str, timeout: float) -> dict:
    source = prompt + candidate + "\n" + tests + "\n"
    with tempfile.TemporaryDirectory(prefix="m23_humaneval_") as directory:
        path = Path(directory) / "candidate.py"
        path.write_text(source)
        start = time.monotonic()
        try:
            completed = subprocess.run(
                [sys.executable, "-I", str(path)],
                cwd=directory,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
                env={"PATH": os.environ.get("PATH", "")},
            )
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "elapsed_seconds": time.monotonic() - start}
        elapsed = time.monotonic() - start
        if completed.returncode == 0:
            status = "pass"
        elif "SyntaxError" in completed.stderr:
            status = "malformed"
        else:
            status = "fail"
        return {
            "status": status,
            "elapsed_seconds": elapsed,
            "returncode": completed.returncode,
            "stderr_tail": completed.stderr[-1000:],
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--bf16", type=Path, required=True)
    parser.add_argument("--littlebit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=5.0)
    args = parser.parse_args()

    tasks = {
        row["task_id"]: row
        for row in (json.loads(line) for line in gzip.open(args.dataset, "rt"))
    }

    def load(path: Path) -> dict:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        return {row["task_id"]: row for row in rows}

    bf16 = load(args.bf16)
    littlebit = load(args.littlebit)
    matched = sorted(set(bf16) & set(littlebit))
    records = []
    for task_id in matched:
        task = tasks[task_id]
        teacher = run_case(
            bf16[task_id]["completion"], task["prompt"], task["test"], args.timeout
        )
        student = run_case(
            littlebit[task_id]["completion"], task["prompt"], task["test"], args.timeout
        )
        records.append({
            "task_id": task_id,
            "bf16": teacher,
            "littlebit_v1": student,
            "regression": teacher["status"] == "pass" and student["status"] != "pass",
            "improvement": teacher["status"] != "pass" and student["status"] == "pass",
        })

    summary = {}
    for name in ("bf16", "littlebit_v1"):
        counts = {}
        for record in records:
            status = record[name]["status"]
            counts[status] = counts.get(status, 0) + 1
        summary[name] = counts
    summary["matched"] = len(matched)
    summary["regressions"] = sum(row["regression"] for row in records)
    summary["improvements"] = sum(row["improvement"] for row in records)
    summary["unchanged"] = sum(
        row["bf16"]["status"] == row["littlebit_v1"]["status"] for row in records
    )
    result = {
        "schema": "m23_humaneval_paired_score_v1",
        "dataset": str(args.dataset),
        "timeout_seconds": args.timeout,
        "summary": summary,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
