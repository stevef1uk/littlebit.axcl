#!/usr/bin/env python3
"""Extract M22A metadata metrics without loading model or activation tensors."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/m22a_layer_analysis"


def read_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def sha256(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while data := f.read(chunk):
            h.update(data)
    return h.hexdigest()


def scalar_map(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    return {k: v for k, v in value.items() if isinstance(v, (str, int, float, bool)) or v is None}


def stage(layer: int, name: str) -> Any | None:
    return read_json(ROOT / f"training/evaluation/layer_{layer:02d}/{name}")


def history_summary(path: Path) -> dict[str, Any]:
    data = read_json(path)
    if not isinstance(data, list) or not data:
        return {"available": False, "path": str(path.relative_to(ROOT))}
    points = [x for x in data if isinstance(x, dict)]
    errors = [(x.get("step"), x.get("relative_error")) for x in points if isinstance(x.get("relative_error"), (int, float))]
    if not errors and isinstance(points[0].get("mlp"), dict):
        errors = [(x.get("step"), x.get("mlp", {}).get("relative_error")) for x in points
                  if isinstance(x.get("mlp", {}).get("relative_error"), (int, float))]
    losses = [(x.get("step"), x.get("loss")) for x in points if isinstance(x.get("loss"), (int, float))]
    result: dict[str, Any] = {
        "available": True,
        "path": str(path.relative_to(ROOT)),
        "points": len(points),
        "first_step": points[0].get("step"),
        "last_step": points[-1].get("step"),
    }
    if errors:
        best = min(errors, key=lambda x: x[1])
        result.update({
            "first_error": errors[0][1],
            "final_error": errors[-1][1],
            "best_error": best[1],
            "best_step": best[0],
            "last_10pct_error_improvement": errors[max(0, int(len(errors) * 0.9))][1] - errors[-1][1],
            "last_25pct_error_improvement": errors[max(0, int(len(errors) * 0.75))][1] - errors[-1][1],
        })
    if losses:
        result.update({"first_loss": losses[0][1], "final_loss": losses[-1][1], "min_loss": min(x[1] for x in losses)})
    return result


def log_summary(layer: int, stage_name: str) -> dict[str, Any]:
    path = ROOT / f"training/logs/automated_v1/layer_{layer:02d}_{stage_name}.log"
    result: dict[str, Any] = {"available": path.exists(), "path": str(path.relative_to(ROOT))}
    if not path.exists():
        return result
    text = path.read_text(errors="replace")
    for label, pattern in {
        "seconds": r"Total seconds:\s*([0-9.eE+-]+)",
        "initial_error": r"Initial error:\s*([0-9.eE+-]+)",
        "final_error": r"Final error:\s*([0-9.eE+-]+)",
        "best_error": r"Best error:\s*([0-9.eE+-]+)",
        "final_loss": r"Final loss:\s*([0-9.eE+-]+)",
        "best_step": r"Best checkpoint step:\s*(\d+)",
    }.items():
        match = re.search(pattern, text)
        if match:
            result[label] = float(match.group(1)) if "." in match.group(1) or "e" in match.group(1).lower() else int(match.group(1))
    return result


def split_metrics(obj: Any, split: str) -> dict[str, Any]:
    if not isinstance(obj, dict):
        return {}
    value = obj.get(split)
    return scalar_map(value)


def extract_layer(layer: int) -> dict[str, Any]:
    d = ROOT / f"training/evaluation/layer_{layer:02d}"
    compact = ROOT / f"models/littlebit_compact_v1/layer_{layer:02d}"
    manifest = read_json(compact / "manifest.json")
    validation = read_json(compact / "validation.json")
    gate = stage(layer, "gate_proj/packed_evaluation.json")
    up = stage(layer, "up_proj/packed_evaluation.json")
    joint = stage(layer, "swiglu_joint_v1/packed_evaluation.json")
    residual = stage(layer, "swiglu_joint_v1/residual_fp32_test_v1.json")
    complete = stage(layer, "swiglu_joint_v1/complete_mlp_test_v1.json")
    down = stage(layer, "down_proj_dense_v1/quantization_v1.json")
    record: dict[str, Any] = {
        "layer": layer,
        "classification": "STANDARDIZED_V1" if manifest else "LEGACY_OR_MISSING",
        "manifest_path": str((compact / "manifest.json").relative_to(ROOT)) if manifest else None,
        "validation_path": str((compact / "validation.json").relative_to(ROOT)) if validation else None,
        "manifest": manifest,
        "compact_validation": validation,
        "gate": gate,
        "up": up,
        "joint": joint,
        "residual_test": residual,
        "complete": complete,
        "down": down,
        "histories": {
            "gate": history_summary(d / "gate_proj/history.json"),
            "up": history_summary(d / "up_proj/history.json"),
            "joint": history_summary(d / "swiglu_joint_v1/history.json"),
            "down": history_summary(d / "down_proj_dense_v1/history.json"),
        },
        "logs": {
            "gate": log_summary(layer, "02_train_gate"),
            "up": log_summary(layer, "04_train_up"),
            "joint": log_summary(layer, "06_joint_train"),
            "down": log_summary(layer, "11_down_train"),
        },
    }
    weights = compact / "weights.npz"
    if weights.exists():
        record["artifact"] = {
            "path": str(weights.relative_to(ROOT)),
            "bytes": weights.stat().st_size,
            "sha256": sha256(weights),
        }
    return record


def compact_row(record: dict[str, Any]) -> dict[str, Any]:
    layer = record["layer"]
    v = record.get("compact_validation") or {}
    splits = v.get("splits", {}) if isinstance(v, dict) else {}
    result: dict[str, Any] = {"layer": layer, "classification": record["classification"]}
    manifest = record.get("manifest") or {}
    for key in ("rank", "joint_step", "down_step", "payload_bytes", "payload_mib", "weight_gain", "down_group_size"):
        result[key] = manifest.get(key)
    artifact = record.get("artifact") or {}
    result["weights_bytes"] = artifact.get("bytes")
    result["weights_sha256"] = artifact.get("sha256")
    for split in ("validation", "test"):
        s = splits.get(split, {})
        result[f"complete_{split}_relative_l2"] = s.get("relative_error_vs_teacher")
        result[f"complete_{split}_cosine"] = s.get("mean_cosine_vs_teacher")
    for branch in ("gate", "up"):
        obj = record.get(branch) or {}
        for split in ("validation", "test"):
            s = obj.get(split, {}) if isinstance(obj, dict) else {}
            for key in ("relative_rmse", "cosine", "token_error_mean", "token_error_median", "token_error_p95", "token_error_p99", "top_1pct_token_energy_fraction"):
                result[f"{branch}_{split}_{key}"] = s.get(key)
    for split in ("validation", "test"):
        s = (record.get("joint") or {}).get("splits", {}).get(split, {}).get("joint", {}).get("mlp", {})
        for key in ("relative_error", "mean_cosine"):
            result[f"joint_{split}_{key}"] = s.get(key)
    s = (record.get("residual_test") or {}).get("splits", {}).get("test", {}).get("residual_V_2_1", {})
    result["residual_test_mlp_teacher"] = s.get("mlp_vs_teacher", {}).get("relative_error")
    result["residual_test_mlp_packed"] = s.get("mlp_vs_packed", {}).get("relative_error")
    result["residual_test_mlp_cosine"] = s.get("mlp_vs_packed", {}).get("mean_cosine")
    for split, source in (("validation", (record.get("complete") or {}).get("splits", {}).get("validation", {})),
                          ("test", (record.get("complete") or {}).get("splits", {}).get("test", {}))):
        for key in ("original_FP32", "compensated_FP32", "original_INT4_G32", "compensated_INT4_G32", "ideal_packed"):
            value = source.get(key, {}) if isinstance(source, dict) else {}
            result[f"complete_{split}_{key}_error"] = value.get("relative_error")
            result[f"complete_{split}_{key}_cosine"] = value.get("mean_cosine")
    q = record.get("down") or {}
    comparison = q.get("comparison", {}) if isinstance(q, dict) else {}
    for variant in ("FP32", "INT4_G32"):
        value = comparison.get(variant, {}) if isinstance(comparison, dict) else {}
        result[f"down_original_{variant}_mlp_error"] = value.get("original_error")
        result[f"down_compensated_{variant}_mlp_error"] = value.get("compensated_error")
        detail = (q.get("original", {}) if variant == "FP32" else q.get("quantization", {}))
        result[f"down_{variant}_quant_error"] = detail.get("weight_relative_error") if isinstance(detail, dict) else None
    for name, hist in (record.get("histories") or {}).items():
        result[f"{name}_best_step"] = hist.get("best_step")
        result[f"{name}_final_step"] = hist.get("last_step")
        result[f"{name}_final_error"] = hist.get("final_error")
        result[f"{name}_best_error"] = hist.get("best_error")
        result[f"{name}_last_10pct_improvement"] = hist.get("last_10pct_error_improvement")
        result[f"{name}_last_25pct_improvement"] = hist.get("last_25pct_error_improvement")
    for name, log in (record.get("logs") or {}).items():
        result[f"{name}_duration_seconds"] = log.get("seconds")
    return result


def inventory() -> dict[str, Any]:
    roots = [
        "training/evaluation",
        "training/logs/automated_v1",
        "training/automation_v1",
        "training/checkpoints",
        "training/activations",
        "training/activations/streaming_teacher_v1",
        "models/littlebit_compact_v1",
        "runtime/compact_mlp.py",
        "training/compress_all_layers.py",
    ]
    retained = []
    for root in roots:
        base = ROOT / root
        if base.is_file():
            retained.append({"path": root, "bytes": base.stat().st_size, "kind": "file"})
        elif base.exists():
            files = [p for p in base.rglob("*") if p.is_file()]
            retained.append({
                "path": root,
                "kind": "directory",
                "file_count": len(files),
                "bytes": sum(p.stat().st_size for p in files),
            })
    layer_counts = {}
    for n in range(48):
        tag = f"layer_{n:02d}"
        layer_counts[tag] = {
            "compact_manifest": (ROOT / "models/littlebit_compact_v1" / tag / "manifest.json").exists(),
            "compact_validation": (ROOT / "models/littlebit_compact_v1" / tag / "validation.json").exists(),
            "heldout_test_activation": (ROOT / "training/activations" / tag / "real_coding_v1/test.pt").exists(),
            "train_activation": (ROOT / "training/activations" / tag / "real_coding_v1/train.pt").exists(),
            "validation_activation": (ROOT / "training/activations" / tag / "real_coding_v1/validation.pt").exists(),
            "complete_evaluation": (ROOT / "training/evaluation" / tag / "swiglu_joint_v1/complete_mlp_test_v1.json").exists(),
            "automation_complete": (ROOT / "training/automation_v1" / tag / "complete.json").exists(),
        }
    return {
        "generated_by": "research/m22a_layer_analysis/scripts/inventory_metrics.py",
        "root": str(ROOT),
        "retained_roots": retained,
        "layer_artifacts": layer_counts,
        "missing_or_not_expected": [
            "Layer 0 is not represented by models/littlebit_compact_v1; its legacy hybrid evidence is in prior reports/logs.",
            "Most intermediate per-layer train/validation tensors and checkpoints were removed by the automated cleanup after export.",
            "Original dense weight matrices and full binary factors are not loaded or expanded by this investigation.",
            "Tensor-level outlier diagnostics were deferred while HumanEval held exclusive GPU access and high CPU/RAM utilization.",
        ],
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scripts").mkdir(exist_ok=True)
    (OUT / "results").mkdir(exist_ok=True)
    records = [extract_layer(layer) for layer in range(48)]
    (OUT / "layer_metrics.json").write_text(json.dumps({
        "schema": "m22a_layer_metrics_v1",
        "generated_by": "scripts/inventory_metrics.py",
        "records": records,
    }, indent=2))
    rows = [compact_row(r) for r in records]
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / "layer_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "asset_inventory.json").write_text(json.dumps(inventory(), indent=2))
    print(f"wrote {len(records)} layer records and {len(fields)} CSV columns")


if __name__ == "__main__":
    main()
