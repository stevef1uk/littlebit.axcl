#!/usr/bin/env python3
"""M22G gate-only sensitivity-aware objectives with fixed V1 up."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "LittleBit"))
from quantization.utils import quant_util  # noqa: F401
from quantization.functions import STEBinary
from quantization.modules.littlebit import LittleBitLinear


def teacher(layer: int, branch: str, device: torch.device) -> torch.Tensor:
    root = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    key = f"model.layers.{layer}.mlp.{branch}_proj.weight"
    with safe_open(str(root / index[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key).float().to(device)


def model_from_checkpoint(path: Path, device: torch.device) -> nn.Module:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    latent = ck["latent_parameters"]
    module = nn.Linear(5120, 13824, bias=False, device="meta")
    module.__class__ = LittleBitLinear
    module.__quant_convert__(
        do_train=False, quant_func=STEBinary, split_dim=3712,
        eff_bit=None, residual=False, use_itq=False,
    )
    module = module.to_empty(device=device)
    for name in ("U", "V", "u1", "u2", "v1", "v2"):
        setattr(module, name, nn.Parameter(
            latent[name].to(device=device, dtype=torch.float32)
        ))
    for name in ("_eff_bit_target", "_split_dim_final", "_eff_bit_actual"):
        setattr(module, name, ck["student"][name].to(device))
    module.do_train = True
    module._binarized = False
    return module


def metrics(pred: torch.Tensor, target: torch.Tensor) -> dict:
    diff = pred - target
    token = diff.norm(dim=-1) / target.norm(dim=-1).clamp_min(1e-12)
    return {
        "relative_l2": float(diff.square().sum().div(target.square().sum()).sqrt()),
        "mean_token_error": float(token.mean()),
        "median_token_error": float(token.median()),
        "p95_token_error": float(torch.quantile(token, .95)),
        "cosine": float(F.cosine_similarity(pred, target, dim=-1).mean()),
    }


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return copy.deepcopy(value)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--execute", action="store_true")
    p.add_argument("--mode", choices=("sensitivity", "nonlinear"), required=True)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--output-root", required=True)
    p.add_argument("--layer", type=int, default=4)
    p.add_argument("--data-root", default=None)
    p.add_argument("--gate-checkpoint", default=None)
    p.add_argument("--up-checkpoint", default=None)
    args = p.parse_args()
    if not args.execute:
        raise SystemExit("Pass --execute to run.")
    device = torch.device("cuda:0")
    gate_teacher = teacher(args.layer, "gate", device)
    up_teacher = teacher(args.layer, "up", device)
    gate = model_from_checkpoint(
        Path(args.gate_checkpoint)
        if args.gate_checkpoint
        else ROOT / "research/m22c_energy_aware/results/m22f/projections/A_gate/best_training.pt",
        device,
    )
    up = model_from_checkpoint(
        Path(args.up_checkpoint)
        if args.up_checkpoint
        else ROOT / "research/m22c_energy_aware/results/m22f/projections/A_up/best_training.pt",
        device,
    )
    for param in up.parameters():
        param.requires_grad_(False)
    data_dir = (
        Path(args.data_root)
        if args.data_root
        else ROOT / "training/activations/layer_04/real_coding_v1"
    )
    train = torch.load(data_dir / "train.pt", weights_only=True)
    validation = torch.load(data_dir / "validation.pt", weights_only=True)
    out = ROOT / args.output_root
    out.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.AdamW(
        [p for p in gate.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=0.0,
    )
    rng = torch.Generator(device=device).manual_seed(12345)
    order = torch.randperm(len(train), generator=rng, device=device)
    cursor, history, best = 0, [], None

    @torch.no_grad()
    def evaluate(inputs: torch.Tensor) -> dict:
        gate.eval()
        rows = []
        targets = []
        weighted = []
        for xb_cpu in inputs.split(args.batch_size):
            xb = xb_cpu.to(device)
            gt = xb @ gate_teacher.T
            ut = xb @ up_teacher.T
            gs = gate(xb)
            hidden_t = F.silu(gt) * ut
            hidden_s = F.silu(gs) * ut
            deriv = torch.sigmoid(gt) * (1 + gt * (1 - torch.sigmoid(gt)))
            rows.append((gs - gt).cpu())
            targets.append(gt.cpu())
            weighted.append({
                "gate": (gs - gt).cpu(),
                "hidden": (hidden_s - hidden_t).cpu(),
                "weight": (ut.square() * deriv.square()).cpu(),
            })
        gate_metrics = metrics(torch.cat([x + y for x, y in zip(
            [t for t in []], [])]), torch.empty(0)) if False else metrics(
            torch.cat([t + e for t, e in zip(targets, rows)]), torch.cat(targets)
        )
        werr = 0.0
        wenergy = 0.0
        for row in weighted:
            werr += (row["gate"] * row["weight"].sqrt()).square().sum().item()
            wenergy += row["hidden"].square().sum().item()
        hidden_pred, hidden_target = [], []
        for xb_cpu in inputs.split(args.batch_size):
            xb = xb_cpu.to(device)
            gt = xb @ gate_teacher.T
            ut = xb @ up_teacher.T
            hidden_pred.append((F.silu(gate(xb)) * ut).cpu())
            hidden_target.append((F.silu(gt) * ut).cpu())
        gate.train()
        return {
            **gate_metrics,
            "weighted_gate_relative_l2": (werr / max(wenergy, 1e-30)) ** 0.5,
            "nonlinear_hidden": metrics(
                torch.cat(hidden_pred), torch.cat(hidden_target)
            ),
        }

    for step in range(1, args.steps + 1):
        if cursor + args.batch_size > len(train):
            order = torch.randperm(len(train), generator=rng, device=device)
            cursor = 0
        xb = train[order[cursor:cursor + args.batch_size].cpu()].to(device)
        cursor += args.batch_size
        with torch.no_grad():
            gt = xb @ gate_teacher.T
            ut = xb @ up_teacher.T
            hidden_t = F.silu(gt) * ut
            deriv = torch.sigmoid(gt) * (1 + gt * (1 - torch.sigmoid(gt)))
        gs = gate(xb)
        if args.mode == "sensitivity":
            loss = ((gs - gt).square() * ut.square() * deriv.square()).mean()
            loss = loss / hidden_t.square().mean().clamp_min(1e-12)
        else:
            hidden_s = F.silu(gs) * ut
            loss = F.mse_loss(hidden_s, hidden_t) / hidden_t.square().mean().clamp_min(1e-12)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
        optimizer.step()
        if step % 100 == 0:
            row = {"step": step, "validation": evaluate(validation)}
            history.append(row)
            score = (
                row["validation"]["weighted_gate_relative_l2"]
                if args.mode == "sensitivity"
                else row["validation"]["nonlinear_hidden"]["relative_l2"]
            )
            if best is None or score < best["score"]:
                best = {"score": score, "step": step}
                state = {
                    "student": gate.state_dict(),
                    "configuration": vars(args),
                    "metrics": row["validation"],
                }
                torch.save(state, out / "best.pt")
                torch.save({
                    "schema": "m22g_gate_training_state_v1",
                    "step": step, "configuration": vars(args),
                    "student": cpu_tree(gate.state_dict()),
                    "latent_parameters": {
                        n: p.detach().cpu().clone()
                        for n, p in gate.named_parameters()
                    },
                    "optimizer": cpu_tree(optimizer.state_dict()),
                    "training_state": {
                        "cursor": cursor, "order": order.cpu(),
                        "rng": rng.get_state(), "history": history,
                        "best": best,
                    },
                }, out / "best_training.pt")
    torch.save({"student": gate.state_dict(), "configuration": vars(args)},
               out / "final.pt")
    (out / "history.json").write_text(json.dumps({
        "mode": args.mode, "history": history, "best": best,
    }, indent=2))
    print(out)


if __name__ == "__main__":
    main()
