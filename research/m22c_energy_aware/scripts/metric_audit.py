"""Recompute comparable aggregate and per-token metrics from retained tensors.

This is deliberately separate from the M22B scripts. It reports hidden and
final-MLP reductions separately and records the zero-based tensor positions of
dominant hidden-energy tokens. Execution is guarded and writes a new result.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from guards import fresh_output, guard

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "training"))

_m22b = ROOT / "research/m22b_diagnostics/scripts"
sys.path.insert(0, str(_m22b))
sys.modules.pop("guards", None)
_spec = importlib.util.spec_from_file_location("m22b_audit", _m22b / "audit_compact_mlp.py")
_module = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_module)
projection = _module.projection


def load_teacher_weight_cpu(layer: int, projection_name: str) -> torch.Tensor:
    key = f"model.layers.{layer}.mlp.{projection_name}.weight"
    model_root = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"
    index = json.loads((model_root / "model.safetensors.index.json").read_text())
    with safe_open(str(model_root / index["weight_map"][key]),
                   framework="pt", device="cpu") as handle:
        return handle.get_tensor(key).to(dtype=torch.float32)


def summarize(pred: torch.Tensor, target: torch.Tensor, energy: torch.Tensor) -> dict:
    diff = pred - target
    token_error = diff.norm(dim=-1) / target.norm(dim=-1).clamp_min(1e-12)
    order = torch.argsort(energy, descending=True)
    result = {
        "aggregate_relative_l2": float(diff.square().sum().div(
            target.square().sum().clamp_min(1e-30)).sqrt()),
        "mean_token_relative_l2": float(token_error.mean()),
        "median_token_relative_l2": float(token_error.median()),
        "token_rms_relative_l2": float(token_error.square().mean().sqrt()),
        "p95_token_relative_l2": float(torch.quantile(token_error, .95)),
        "p99_token_relative_l2": float(torch.quantile(token_error, .99)),
        "mean_cosine": float(torch.nn.functional.cosine_similarity(
            pred, target, dim=-1).mean()),
    }
    for pct in (1, 5):
        keep = order[int(len(order) * pct / 100):]
        kept_diff = diff[keep]
        kept_target = target[keep]
        result[f"aggregate_l2_excluding_top_{pct}pct_energy"] = float(
            kept_diff.square().sum().div(
                kept_target.square().sum().clamp_min(1e-30)).sqrt()
        )
        result[f"mean_token_l2_excluding_top_{pct}pct_energy"] = float(
            token_error[keep].mean()
        )
    result["top_energy_positions_zero_based"] = order[:20].tolist()
    result["top_energy_fraction_top_1pct"] = float(
        energy[order[:max(1, len(order) // 100)]].sum() / energy.sum().clamp_min(1e-30)
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--layers", nargs="+", type=int, default=[4, 5, 6, 27, 42, 47])
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    guard(args, min_mem_gib=2.0)
    if args.device != "cpu":
        raise SystemExit("M22D metric audit is CPU-only")
    rows = []
    for layer in args.layers:
        directory = ROOT / f"models/littlebit_compact_v1/layer_{layer:02d}"
        manifest = json.loads((directory / "manifest.json").read_text())
        activation_path = ROOT / (
            f"training/activations/layer_{layer:02d}/real_coding_v1/{args.split}.pt"
        )
        x = torch.load(activation_path, map_location="cpu", weights_only=True).float()
        wg = load_teacher_weight_cpu(layer, "gate_proj")
        wu = load_teacher_weight_cpu(layer, "up_proj")
        wd = load_teacher_weight_cpu(layer, "down_proj")
        manifest_rows = json.loads(
            (activation_path.parent / f"{args.split}_manifest.json").read_text()
        )
        with np.load(directory / "weights.npz", allow_pickle=False) as arrays:
            down = torch.from_numpy(arrays["down_packed"].copy())
            scales = torch.from_numpy(arrays["down_scales"].copy()).float()
            low, high = (down & 15).to(torch.int16), (down >> 4).to(torch.int16)
            codes = torch.stack((low, high), -1).reshape(5120, 13824)
            codes = torch.where(codes >= 8, codes - 16, codes)
            down_weight = codes.float() * scales.repeat_interleave(32, dim=1)
            hidden_error = []
            hidden_target = []
            final_error = []
            final_target = []
            with torch.inference_mode():
                gate_t = x @ wg.T
                up_t = x @ wu.T
                hidden_t = F.silu(gate_t) * up_t
                gate_s = projection(x, arrays, "gate", manifest["gate_scales"], "cpu")
                up_s = projection(x, arrays, "up", manifest["up_scales"], "cpu")
                hidden_s = F.silu(gate_s) * up_s
                final_t = hidden_t @ wd.T
                final_s = hidden_s @ down_weight.T
                hidden_error.append(hidden_s - hidden_t)
                hidden_target.append(hidden_t)
                final_error.append(final_s - final_t)
                final_target.append(final_t)
                del gate_t, up_t, hidden_t, gate_s, up_s, hidden_s, final_t, final_s
        h_err, h_tgt = torch.cat(hidden_error), torch.cat(hidden_target)
        f_err, f_tgt = torch.cat(final_error), torch.cat(final_target)
        h = summarize(h_err + h_tgt, h_tgt, h_tgt.square().sum(-1))
        f = summarize(f_err + f_tgt, f_tgt, f_tgt.square().sum(-1))
        h_order = torch.argsort(h_tgt.square().sum(-1), descending=True)
        f_order = torch.argsort(f_tgt.square().sum(-1), descending=True)
        provenance = []
        for label, order in (("hidden", h_order), ("final", f_order)):
            positions = order[:20].tolist()
            mapped = []
            for position in positions:
                record = next((r for r in manifest_rows
                               if r["activation_offset"] <= position <
                               r["activation_offset"] + r["token_count"]), None)
                mapped.append({"position": position, "manifest": record})
            provenance.append({"energy": label, "tokens": mapped})
        rows.append({"layer": layer, "split": args.split,
                     "hidden": h, "final_mlp": f,
                     "cross_exclusion": {
                         "final_error_excluded_by_hidden_energy": {
                             str(p): float(summarize(f_err + f_tgt, f_tgt,
                                 h_tgt.square().sum(-1))[
                                 f"aggregate_l2_excluding_top_{p}pct_energy"])
                             for p in (1, 5)
                         },
                         "final_error_excluded_by_final_energy": {
                             str(p): float(summarize(f_err + f_tgt, f_tgt,
                                 f_tgt.square().sum(-1))[
                                 f"aggregate_l2_excluding_top_{p}pct_energy"])
                             for p in (1, 5)
                         },
                         "hidden_error_excluded_by_final_energy": {
                             str(p): float(summarize(h_err + h_tgt, h_tgt,
                                 f_tgt.square().sum(-1))[
                                 f"aggregate_l2_excluding_top_{p}pct_energy"])
                             for p in (1, 5)
                         },
                         "hidden_error_excluded_by_hidden_energy": {
                             str(p): float(summarize(h_err + h_tgt, h_tgt,
                                 h_tgt.square().sum(-1))[
                                 f"aggregate_l2_excluding_top_{p}pct_energy"])
                             for p in (1, 5)
                         }
                     }, "dominant_token_provenance": provenance})
        del x, wg, wu, wd, down_weight, h_err, h_tgt, f_err, f_tgt
    out = fresh_output(f"metric_audit_{args.split}_v2.json")
    out.write_text(json.dumps({"schema": "m22d_metric_audit_v1", "rows": rows}, indent=2))
    print(out)


if __name__ == "__main__":
    main()
