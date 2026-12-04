"""Memory-bounded M23 screen using a fresh process for every model load."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCREEN = ROOT / "research/m22c_energy_aware/scripts/m23_initial_screen.py"


def run(
    corpus: Path,
    output: Path,
    *,
    teacher_only: bool = False,
    teacher_logits: Path | None = None,
    group: str | None = None,
) -> None:
    command = [
        sys.executable,
        str(SCREEN),
        "--corpus",
        str(corpus),
        "--output",
        str(output),
    ]
    if teacher_only:
        command.append("--teacher-only")
    elif teacher_logits is not None and group is not None:
        command += ["--teacher-logits", str(teacher_logits), "--groups", group]
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.corpus.read_text())
    names = (
        "fully_compressed_v1",
        "dense_int4_38_44",
        "bf16_42_47",
        "dense_int4_42_47",
        "dense_int4_all",
    )
    rows = {name: [] for name in ("original_bf16", *names)}
    with tempfile.TemporaryDirectory(prefix="m23_pair_") as temporary:
        temporary_path = Path(temporary)
        for index, row in enumerate(source["rows"]):
            one = dict(source)
            one["rows"] = [row]
            corpus = temporary_path / "corpus.json"
            corpus.write_text(json.dumps(one))
            teacher_output = temporary_path / "teacher.json"
            run(corpus, teacher_output, teacher_only=True)
            teacher_logits = teacher_output.with_name("m23_teacher_logits.float16.pt")
            teacher = json.loads(teacher_output.read_text())
            rows["original_bf16"].append({
                "index": index,
                "student_target_nll": teacher["student_target_nll"],
                "teacher_target_nll": teacher["teacher_target_nll"],
                "nll_degradation": 0.0,
                "teacher_to_student_kl": 0.0,
                "top1_agreement": 1.0,
            })
            for name in names:
                candidate_output = temporary_path / f"{name}.json"
                run(
                    corpus,
                    candidate_output,
                    teacher_logits=teacher_logits,
                    group=name,
                )
                result = json.loads(candidate_output.read_text())["results"][0]
                result["index"] = index
                rows[name].append(result)
    results = []
    for name, values in rows.items():
        result = {
            "name": name,
            "corpus_rows": len(values),
            "student_target_nll": sum(v["student_target_nll"] for v in values) / len(values),
            "teacher_target_nll": sum(v["teacher_target_nll"] for v in values) / len(values),
            "nll_degradation": sum(v["nll_degradation"] for v in values) / len(values),
            "teacher_to_student_kl": sum(v["teacher_to_student_kl"] for v in values) / len(values),
            "top1_agreement": sum(v["top1_agreement"] for v in values) / len(values),
            "per_sequence": values,
            "peak_rss_mib": max(v.get("peak_rss_mib", 0.0) for v in values),
            "peak_vram_allocated_mib": max(
                v.get("peak_vram_allocated_mib") or 0.0 for v in values
            ),
        }
        results.append(result)
    v1 = next(v for v in results if v["name"] == "fully_compressed_v1")
    for result in results:
        result["fraction_of_v1_nll_degradation_recovered"] = (
            (v1["nll_degradation"] - result["nll_degradation"])
            / v1["nll_degradation"]
            if v1["nll_degradation"] else None
        )
    args.output.write_text(json.dumps({
        "schema": "m23_subprocess_pair_screen_v1",
        "corpus": str(args.corpus),
        "corpus_rows": len(source["rows"]),
        "results": results,
    }, indent=2))
    print(args.output)


if __name__ == "__main__":
    main()
