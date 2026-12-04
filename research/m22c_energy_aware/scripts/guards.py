from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/m22c_energy_aware/results"


def guard(args, min_mem_gib: float = 1.0) -> None:
    if not getattr(args, "execute", False):
        raise SystemExit("preparation only: rerun with --execute after authorization")
    if os.environ.get("M22C_AUTHORIZED") != "1":
        raise SystemExit("refusing: set M22C_AUTHORIZED=1 after explicit authorization")
    if os.environ.get("CUDA_VISIBLE_DEVICES") is None:
        raise SystemExit("refusing: set CUDA_VISIBLE_DEVICES explicitly")
    if subprocess.run(["pgrep", "-af", "run_humaneval_overnight"],
                      capture_output=True).returncode == 0:
        raise SystemExit("refusing: HumanEval process is active")
    mem = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
    if mem < min_mem_gib * 1024 * 1024:
        raise SystemExit("refusing: insufficient MemAvailable")
    if shutil.disk_usage(ROOT).free < 15 * 2**30:
        raise SystemExit("refusing: less than 15 GiB free disk")
    OUT.mkdir(parents=True, exist_ok=True)


def fresh_output(name: str) -> Path:
    path = OUT / name
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    return path
