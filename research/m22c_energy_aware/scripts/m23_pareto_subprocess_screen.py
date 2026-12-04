"""Evaluate selected INT4 hybrids with one fresh process per model load."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCREEN = ROOT / "research/m22c_energy_aware/scripts/m23_initial_screen.py"


def run(corpus, output, *, teacher_only=False, teacher_logits=None, group=None):
    command = [
        sys.executable, str(SCREEN), "--corpus", str(corpus), "--output", str(output)
    ]
    if teacher_only:
        command.append("--teacher-only")
    else:
        command += ["--teacher-logits", str(teacher_logits), "--groups", group]
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", required=True)
    args = parser.parse_args()
    source = json.loads(args.corpus.read_text())
    rows = {name: [] for name in args.groups}
    teachers = []
    with tempfile.TemporaryDirectory(prefix="m23_pareto_") as temporary:
        directory = Path(temporary)
        for index, row in enumerate(source["rows"]):
            one = dict(source)
            one["rows"] = [row]
            corpus = directory / "corpus.json"
            corpus.write_text(json.dumps(one))
            teacher_output = directory / "teacher.json"
            run(corpus, teacher_output, teacher_only=True)
            teachers.append(json.loads(teacher_output.read_text()))
            teacher_logits = directory / "m23_teacher_logits.float16.pt"
            for name in args.groups:
                candidate_output = directory / f"{name}.json"
                run(
                    corpus,
                    candidate_output,
                    teacher_logits=teacher_logits,
                    group=name,
                )
                result = json.loads(candidate_output.read_text())["results"][0]
                result["index"] = index
                rows[name].append(result)
    teacher_nll = sum(row["teacher_target_nll"] for row in teachers) / len(teachers)
    results = []
    for name, values in rows.items():
        nll = sum(row["student_target_nll"] for row in values) / len(values)
        result = {
            "name": name,
            "corpus_rows": len(values),
            "student_target_nll": nll,
            "teacher_target_nll": teacher_nll,
            "nll_degradation": nll - teacher_nll,
            "teacher_to_student_kl": sum(
                row["teacher_to_student_kl"] for row in values
            ) / len(values),
            "top1_agreement": sum(row["top1_agreement"] for row in values)
            / len(values),
            "per_sequence": values,
            "peak_rss_mib": max(row["peak_rss_mib"] for row in values),
            "peak_vram_allocated_mib": max(
                row["peak_vram_allocated_mib"] or 0.0 for row in values
            ),
        }
        results.append(result)
    args.output.write_text(json.dumps({
        "schema": "m23_pareto_subprocess_screen_v1",
        "corpus": str(args.corpus),
        "corpus_rows": len(source["rows"]),
        "teacher_target_nll": teacher_nll,
        "results": results,
    }, indent=2))
    print(args.output)


if __name__ == "__main__":
    main()
