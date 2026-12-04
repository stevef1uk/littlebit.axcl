#!/usr/bin/env python3
"""Recover M22H corpus files from exact local/container sources."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/m22c_energy_aware/results/m22h/recovered_sources"
CONTAINER = "littlebit-pulsar2-gpu"
PY_ROOT = Path("/home/stevef/.local/share/uv/python/cpython-3.12.12-linux-x86_64-gnu/lib/python3.12")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    manifests = []
    seen = set()
    for layer in (6, 42):
        source = ROOT / f"training/activations/layer_{layer:02d}/real_coding_v1"
        for split in ("train", "validation", "test"):
            for record in json.loads((source / f"{split}_manifest.json").read_text()):
                key = record["path"]
                if key not in seen:
                    manifests.append(record)
                    seen.add(key)
    OUT.mkdir(parents=True, exist_ok=False)
    rows = []
    for record in manifests:
        original = Path(record["path"])
        relative = original.relative_to("/")
        destination = OUT / "files" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if str(original).startswith("/usr/local/lib/python3.12/"):
            suffix = original.relative_to("/usr/local/lib/python3.12")
            candidate = PY_ROOT / suffix
            if not candidate.exists() or sha256(candidate) != record["sha256"]:
                raise RuntimeError(f"Python hash mismatch: {original}")
            shutil.copy2(candidate, destination)
            source_kind = "local_cpython_3.12.12"
        elif str(original).startswith("/usr/include/"):
            subprocess.run(
                ["docker", "cp", f"{CONTAINER}:{original}", str(destination)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            if sha256(destination) != record["sha256"]:
                raise RuntimeError(f"Header hash mismatch: {original}")
            source_kind = "pulsar2_container"
        else:
            raise RuntimeError(f"Unsupported source prefix: {original}")
        rows.append({
            "original_path": str(original),
            "recovered_path": str(destination.relative_to(ROOT)),
            "sha256": record["sha256"],
            "source_kind": source_kind,
        })
    image = subprocess.check_output(
        ["docker", "inspect", "pulsar2:4.2", "--format", "{{.Id}}"],
        text=True,
    ).strip()
    (OUT / "source_remapping.json").write_text(json.dumps({
        "schema": "m22h_source_remapping_v1",
        "container": CONTAINER,
        "image": image,
        "python_root": str(PY_ROOT),
        "files": rows,
    }, indent=2))
    print(OUT)


if __name__ == "__main__":
    main()
