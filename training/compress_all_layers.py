import argparse
import fcntl
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path("/workspace")
LOGS = ROOT / "training/logs/automated_v1"
STATE = ROOT / "training/automation_v1"

LOGS.mkdir(parents=True, exist_ok=True)
STATE.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--start", type=int, required=True)
parser.add_argument("--end", type=int, required=True)
parser.add_argument("--cleanup", action="store_true")
args = parser.parse_args()

assert 4 <= args.start <= args.end <= 47

lock = (STATE / "pipeline.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

MIN_FREE_GIB = 28
RESERVE_GIB = 15


def free_gib():
    return shutil.disk_usage(ROOT).free / 2**30


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def run_stage(layer, name, script, arguments):
    tag = f"layer_{layer:02d}"
    directory = STATE / tag
    directory.mkdir(exist_ok=True)

    marker = directory / f"{name}.json"
    logfile = LOGS / f"{tag}_{name}.log"

    command = [
        sys.executable, "-u",
        str(ROOT / "training" / script),
        *map(str, arguments),
    ]

    if marker.exists():
        record = json.loads(marker.read_text())
        assert record["command"] == command
        assert record["status"] == "PASS"
        print(f"{tag} {name}: already completed")
        return

    if logfile.exists():
        raise RuntimeError(
            f"Previous incomplete stage: {logfile}. "
            "Inspect before retrying."
        )

    if free_gib() < RESERVE_GIB:
        raise RuntimeError("Disk reserve reached")

    print(f"\n=== {tag} / {name} ===", flush=True)
    print("Command:", " ".join(command), flush=True)

    start = time.perf_counter()

    with logfile.open("x") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()

        code = process.wait()

    if code != 0:
        raise RuntimeError(
            f"{tag} {name} failed: exit {code}"
        )

    elapsed = time.perf_counter() - start

    write_json(marker, {
        "status": "PASS",
        "command": command,
        "seconds": elapsed,
        "log": str(logfile),
    })

    print(f"{name}: PASS ({elapsed:.2f}s)", flush=True)


def validate_compact(layer):
    tag = f"layer_{layer:02d}"
    directory = ROOT / "models/littlebit_compact_v1" / tag

    manifest = json.loads(
        (directory / "manifest.json").read_text()
    )

    validation = json.loads(
        (directory / "validation.json").read_text()
    )

    weights = directory / "weights.npz"

    assert manifest["layer"] == layer
    assert manifest["format"] == "littlebit_compact_v1"
    assert manifest["passes"] == [2, 1]
    assert weights.stat().st_size == 57607602

    digest = sha256(weights)

    assert validation["layer"] == layer
    assert validation["weights_sha256"] == digest
    assert validation["payload_bytes"] == 57604096
    assert validation["weights_exact"] is True
    assert validation["calibration_exact"] is True
    assert validation["tf32"] is False

    assert validation["joint_step"] == manifest["joint_step"]
    assert validation["down_step"] == manifest["down_step"]

    import math

    for split in ("validation", "test"):
        result = validation["splits"][split]

        assert result["tokens"] == 4096
        assert result["swiglu_exact"] is True
        assert result["mlp_exact"] is True
        assert result["max_absolute_difference"] == 0.0

        error = result["relative_error_vs_teacher"]
        cosine = result["mean_cosine_vs_teacher"]

        assert math.isfinite(error) and error >= 0
        assert math.isfinite(cosine)
        assert -1.000001 <= cosine <= 1.000001

    return {
        "layer": layer,
        "weights_sha256": sha256(weights),
        "weights_bytes": weights.stat().st_size,
        "manifest": manifest,
        "validation": validation,
    }


def cleanup(layer, record):
    tag = f"layer_{layer:02d}"

    compact = ROOT / "models/littlebit_compact_v1" / tag
    checkpoints = ROOT / "training/checkpoints" / tag
    activations = ROOT / "training/activations" / tag

    assert sha256(compact / "weights.npz") == (
        record["weights_sha256"]
    )

    assert (compact / "validation.json").is_file()

    files = []

    for stage in (
        "gate_proj",
        "up_proj",
        "swiglu_joint_v1",
        "down_proj_dense_v1",
    ):
        for name in ("best.pt", "final.pt"):
            files.append(checkpoints / stage / name)

    for split in ("train", "validation"):
        files.append(
            activations / "swiglu_residual_fp32_v1"
            / f"{split}.pt"
        )

    # Keep held-out test activations.
    for split in ("train", "validation"):
        files.append(
            activations / "real_coding_v1"
            / f"{split}.pt"
        )

    assert (
        activations / "real_coding_v1/test.pt"
    ).is_file()

    for path in files:
        assert path.is_file(), path
        assert not path.is_symlink(), path

    inventory = [
        {
            "path": str(path),
            "bytes": path.stat().st_size,
        }
        for path in files
    ]

    write_json(
        STATE / tag / "cleanup_plan.json",
        inventory,
    )

    total = sum(item["bytes"] for item in inventory)

    for path in files:
        path.unlink()
        print("Removed:", path, flush=True)

    write_json(
        STATE / tag / "cleanup_complete.json",
        {
            "reclaimed_bytes": total,
            "free_gib": free_gib(),
        },
    )

    print("Reclaimed GiB:", total / 2**30)


def compress(layer):
    tag = f"layer_{layer:02d}"
    directory = STATE / tag
    directory.mkdir(exist_ok=True)

    complete = directory / "complete.json"

    if complete.exists():
        record = json.loads(complete.read_text())
        actual = validate_compact(layer)

        assert actual["weights_sha256"] == (
            record["weights_sha256"]
        )

        print(f"{tag}: already complete")
        return

    if free_gib() < MIN_FREE_GIB:
        raise RuntimeError(
            f"Insufficient disk space: {free_gib():.2f} GiB"
        )

    start = time.perf_counter()

    base = ["--layer", layer]
    run = base + ["--run", "v1"]

    run_stage(
        layer, "01_activations",
        "stream_teacher_activations.py",
        ["--through", layer],
    )

    for number, projection in (
        ("02", "gate"),
        ("04", "up"),
    ):
        run_stage(
            layer, f"{number}_train_{projection}",
            "train_layer_projection.py",
            base + [
                "--projection", projection,
                "--steps", 1000,
            ],
        )

        run_stage(
            layer,
            f"{int(number)+1:02d}_packed_{projection}",
            "evaluate_layer_projection_packed.py",
            base + ["--projection", projection],
        )

    run_stage(
        layer, "06_joint_train",
        "train_layer_swiglu_joint.py",
        run + ["--steps", 2000],
    )

    run_stage(
        layer, "07_joint_evaluate",
        "evaluate_layer_swiglu_joint.py", run,
    )

    run_stage(
        layer, "08_residual_calibrate",
        "evaluate_layer_residual_fp32.py", run,
    )

    run_stage(
        layer, "09_residual_confirm",
        "confirm_layer_residual_fp32.py", run,
    )

    run_stage(
        layer, "10_down_prepare",
        "prepare_layer_down_activations.py", base,
    )

    run_stage(
        layer, "11_down_train",
        "train_layer_down_dense.py",
        base + ["--steps", 1000],
    )

    run_stage(
        layer, "12_down_quantization",
        "evaluate_layer_down_quantization.py", base,
    )

    run_stage(
        layer, "13_complete_evaluate",
        "evaluate_layer_complete_mlp.py", run,
    )

    run_stage(
        layer, "14_compact_export",
        "export_compact_mlp.py", base,
    )

    run_stage(
        layer, "15_compact_validate",
        "validate_compact_mlp.py", base,
    )

    record = validate_compact(layer)

    record["seconds"] = time.perf_counter() - start
    record["cleanup_requested"] = args.cleanup

    write_json(complete, record)

    print(f"\n=== {tag} COMPLETE ===")
    print("Elapsed seconds:", record["seconds"])
    print("Compact SHA256:", record["weights_sha256"])
    print(json.dumps(record["validation"], indent=2))

    if args.cleanup:
        cleanup(layer, record)

    print("Available disk GiB:", free_gib())


print("=== AUTOMATED COMPRESSION V1 ===")
print("Layers:", args.start, "through", args.end)
print("Cleanup enabled:", args.cleanup)
print("Available disk GiB:", free_gib())

for layer in range(args.start, args.end + 1):
    compress(layer)

print("\nAUTOMATED COMPRESSION COMPLETE")
