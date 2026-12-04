"""Safety guards shared by M22B scripts.

No M22B experiment may run accidentally: callers must pass --execute and set
M22B_AUTHORIZED=1 after the user has explicitly authorized the workload.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/m22b_diagnostics"


def require_authorized() -> None:
    if os.environ.get("M22B_AUTHORIZED") != "1":
        raise SystemExit("refusing: set M22B_AUTHORIZED=1 after explicit authorization")
    if os.environ.get("CUDA_VISIBLE_DEVICES") in (None,):
        raise SystemExit("refusing: set CUDA_VISIBLE_DEVICES explicitly")
    if subprocess.run(["pgrep", "-af", "run_humaneval_overnight"], capture_output=True).returncode == 0:
        raise SystemExit("refusing: HumanEval process is active")


def require_resources(min_mem_gib: float = 4.0, min_disk_gib: float = 15.0) -> None:
    mem_kib = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
    if mem_kib < min_mem_gib * 1024 * 1024:
        raise SystemExit(f"refusing: MemAvailable below {min_mem_gib} GiB")
    free_gib = shutil.disk_usage(ROOT).free / 2**30
    if free_gib < min_disk_gib:
        raise SystemExit(f"refusing: free disk below {min_disk_gib} GiB")


def execute_guard(args, *, min_mem_gib: float = 4.0) -> None:
    if not getattr(args, "execute", False):
        raise SystemExit("preparation only: rerun with --execute after authorization")
    require_authorized()
    require_resources(min_mem_gib=min_mem_gib)
    OUT.joinpath("results").mkdir(parents=True, exist_ok=True)


def output_path(name: str) -> Path:
    path = OUT / "results" / name
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing result: {path}")
    return path
