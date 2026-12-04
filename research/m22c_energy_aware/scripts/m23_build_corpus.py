"""Build a disjoint 32-sequence teacher-forced coding corpus."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"
SOURCE = ROOT / "training/activations/real_coding_v1"
RECOVERED = (
    ROOT
    / "research/m22c_energy_aware/results/m22h/recovered_sources/files"
)
OUTPUT = ROOT / "research/m22c_energy_aware/results/teacher_forcing_corpus_m23_32.json"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rows = []
    provenance = []
    source_files = []
    for split in ("validation", "test"):
        manifest_path = SOURCE / f"{split}_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        provenance.append({
            "split": split,
            "manifest": str(manifest_path),
            "manifest_sha256": digest(manifest_path.read_bytes()),
            "source_root": str(RECOVERED if RECOVERED.exists() else SOURCE),
        })
        for record in manifest:
            raw_path = Path(record["path"])
            recovered_path = RECOVERED / raw_path.relative_to("/")
            if recovered_path.exists():
                raw_path = recovered_path
            elif not raw_path.exists():
                source_files = []
                break
            raw = raw_path.read_bytes()
            assert digest(raw) == record["sha256"]
            token_ids = tokenizer(
                raw.decode("utf-8"),
                add_special_tokens=False,
                verbose=False,
            )["input_ids"]
            source_ids = token_ids[
                record["token_start"]:record["token_start"] + record["token_count"]
            ]
            assert len(source_ids) == record["token_count"]
            for offset in range(0, len(source_ids), 256):
                chunk = source_ids[offset:offset + 256]
                if len(chunk) < 128:
                    continue
                rows.append({
                    "index": len(rows),
                    "source_split": split,
                    "source_path": str(raw_path),
                    "source_sha256": record["sha256"],
                    "source_sequence_sha256": record["sequence_sha256"],
                    "source_token_offset": record["token_start"] + offset,
                    "input_ids": chunk,
                    "attention_mask": [1] * len(chunk),
                    "prompt_token_count": 1,
                    "continuation_token_start": 1,
                    "sequence_token_count": len(chunk),
                    "sequence_sha256": digest(json.dumps(chunk).encode()),
                })
                if len(rows) == 32:
                    break
            if len(rows) == 32:
                break
        if len(rows) == 32:
            break
    if len(rows) < 32:
        rows = []
        provenance = [{
            "mode": "repository_coding_files",
            "reason": "activation manifest source files are not retained",
        }]
        candidates = sorted(
            path for root in (ROOT / "runtime", ROOT / "evaluation", ROOT / "research")
            for path in root.rglob("*.py")
            if ".venv" not in path.parts and "__pycache__" not in path.parts
            and "results" not in path.parts
        )
        for raw_path in candidates:
            raw = raw_path.read_bytes()
            token_ids = tokenizer(
                raw.decode("utf-8", errors="replace"),
                add_special_tokens=False,
                verbose=False,
            )["input_ids"]
            for offset in range(0, len(token_ids), 256):
                chunk = token_ids[offset:offset + 256]
                if len(chunk) < 128:
                    continue
                rows.append({
                    "index": len(rows),
                    "source_split": "repository",
                    "source_path": str(raw_path),
                    "source_sha256": digest(raw),
                    "source_token_offset": offset,
                    "input_ids": chunk,
                    "attention_mask": [1] * len(chunk),
                    "prompt_token_count": 1,
                    "continuation_token_start": 1,
                    "sequence_token_count": len(chunk),
                    "sequence_sha256": digest(json.dumps(chunk).encode()),
                })
                if len(rows) == 32:
                    break
            if len(rows) == 32:
                break
    assert len(rows) == 32
    OUTPUT.write_text(json.dumps({
        "schema": "m23_teacher_forcing_corpus_v1",
        "purpose": "independent coding validation",
        "tokenizer": str(MODEL),
        "tokenizer_files": {
            "tokenizer.json": digest((MODEL / "tokenizer.json").read_bytes()),
            "tokenizer_config.json": digest((MODEL / "tokenizer_config.json").read_bytes()),
        },
        "max_length": 256,
        "source_splits": sorted({row["source_split"] for row in rows}),
        "human_eval_used": False,
        "provenance": provenance,
        "rows": rows,
    }, indent=2))
    print(OUTPUT)


if __name__ == "__main__":
    main()
