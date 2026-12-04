#!/usr/bin/env python3
"""Layer-42 FP32 rank controls for M22I."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[3]


def load_teacher(layer: int, branch: str) -> torch.Tensor:
    model = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    key = f"model.layers.{layer}.mlp.{branch}_proj.weight"
    with safe_open(str(model / index[key]), framework="pt", device="cpu") as handle:
        return handle.get_tensor(key).float()


def factors_from_svd(weight: torch.Tensor, rank: int, device: torch.device):
    start = time.time()
    w = weight.to(device)
    with torch.inference_mode():
        u, s, vh = torch.svd_lowrank(w, q=rank, niter=2)
    left = (u * s.unsqueeze(0)).float()
    right = vh.t().float()
    residual = (w - left @ right).square().sum().sqrt() / w.square().sum().sqrt()
    return left, right, float(residual), time.time() - start


class Factor(nn.Module):
    def __init__(self, left: torch.Tensor, right: torch.Tensor):
        super().__init__()
        self.left = nn.Parameter(left.clone())
        self.right = nn.Parameter(right.clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ self.right.t()) @ self.left.t()


def projection_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict:
    diff = pred - target
    token = diff.norm(dim=-1) / target.norm(dim=-1).clamp_min(1e-12)
    return {
        "relative_l2": float(diff.square().sum().div(target.square().sum()).sqrt()),
        "mean_token_error": float(token.mean()),
        "median_token_error": float(token.median()),
        "token_rms_error": float(token.square().mean().sqrt()),
        "p95_token_error": float(torch.quantile(token, .95)),
        "p99_token_error": float(torch.quantile(token, .99)),
        "cosine": float(F.cosine_similarity(pred, target, dim=-1).mean()),
    }


@torch.no_grad()
def evaluate_factor(
    factor: Factor,
    inputs: torch.Tensor,
    teacher_weight: torch.Tensor,
    batch_size: int,
) -> dict:
    rows = []
    target_rows = []
    factor.eval()
    for xb in inputs.split(batch_size):
        pred = factor(xb)
        target = xb @ teacher_weight.t()
        rows.append(pred)
        target_rows.append(target)
    return projection_metrics(torch.cat(rows), torch.cat(target_rows))


def fit_factor(
    left: torch.Tensor,
    right: torch.Tensor,
    train: torch.Tensor,
    teacher_weight: torch.Tensor,
    steps: int,
    batch_size: int,
    lr: float,
) -> tuple[Factor, list[dict]]:
    factor = Factor(left, right).to(train.device)
    optimizer = torch.optim.AdamW(factor.parameters(), lr=lr, weight_decay=0.0)
    order = torch.randperm(len(train), device=train.device, generator=torch.Generator(
        device=train.device
    ).manual_seed(12345))
    cursor = 0
    history = []
    for step in range(1, steps + 1):
        if cursor + batch_size > len(train):
            order = torch.randperm(len(train), device=train.device, generator=torch.Generator(
                device=train.device
            ).manual_seed(12345 + step))
            cursor = 0
        xb = train[order[cursor:cursor + batch_size]]
        cursor += batch_size
        target = xb @ teacher_weight.t()
        pred = factor(xb)
        loss = (pred - target).square().mean() / target.square().mean().clamp_min(1e-12)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(factor.parameters(), 1.0)
        optimizer.step()
        if step % 100 == 0 or step == steps:
            history.append({"step": step, "loss": float(loss.detach())})
    return factor, history


@torch.no_grad()
def evaluate_functional(
    gate: tuple[torch.Tensor, torch.Tensor],
    up: tuple[torch.Tensor, torch.Tensor],
    x: torch.Tensor,
    gate_teacher: torch.Tensor,
    up_teacher: torch.Tensor,
    down_teacher: torch.Tensor,
    batch_size: int,
) -> dict:
    hidden_pred, hidden_target, final_pred, final_target = [], [], [], []
    for xb in x.split(batch_size):
        gt = xb @ gate_teacher.t()
        ut = xb @ up_teacher.t()
        gs = (xb @ gate[1].t()) @ gate[0].t()
        us = (xb @ up[1].t()) @ up[0].t()
        ht = F.silu(gt) * ut
        hs = F.silu(gs) * us
        ft = ht @ down_teacher.t()
        fs = hs @ down_teacher.t()
        hidden_pred.append(hs)
        hidden_target.append(ht)
        final_pred.append(fs)
        final_target.append(ft)
    return {
        "hidden": projection_metrics(torch.cat(hidden_pred), torch.cat(hidden_target)),
        "final_mlp": projection_metrics(torch.cat(final_pred), torch.cat(final_target)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--layer", type=int, default=42)
    parser.add_argument("--rank", type=int, default=3712)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--data-root", required=True)
    args = parser.parse_args()
    if not args.execute:
        raise SystemExit("Pass --execute after authorization.")
    if os.environ.get("M22C_AUTHORIZED") != "1":
        raise SystemExit("Set M22C_AUTHORIZED=1 after explicit authorization.")
    if os.environ.get("CUDA_VISIBLE_DEVICES") in ("", None):
        raise SystemExit("Set CUDA_VISIBLE_DEVICES explicitly for this diagnostic.")
    device = torch.device("cuda:0")
    out = ROOT / args.output_root
    out.mkdir(parents=True, exist_ok=False)
    data = ROOT / args.data_root
    train = torch.load(data / "train.pt", map_location=device, weights_only=True).float()
    validation = torch.load(data / "validation.pt", map_location=device, weights_only=True).float()
    test = torch.load(data / "test.pt", map_location=device, weights_only=True).float()
    teachers = {name: load_teacher(args.layer, name).to(device) for name in ("gate", "up", "down")}
    factors = {}
    rows = {}
    for branch in ("gate", "up"):
        weight = teachers[branch]
        left, right, svd_residual, svd_seconds = factors_from_svd(weight, args.rank, device)
        svd_factor = (left.detach(), right.detach())
        fitted, history = fit_factor(
            left.detach(), right.detach(), train, weight,
            args.steps, args.batch_size, args.lr,
        )
        fitted_factor = (fitted.left.detach(), fitted.right.detach())
        factors[branch] = {"svd": svd_factor, "fit": fitted_factor}
        torch.save(
            {"left": left.detach().cpu(), "right": right.detach().cpu()},
            out / f"{branch}_svd_rank{args.rank}.pt",
        )
        torch.save(
            {"left": fitted.left.detach().cpu(), "right": fitted.right.detach().cpu(),
             "history": history},
            out / f"{branch}_activation_fit_rank{args.rank}.pt",
        )
        rows[branch] = {
            "shape": list(weight.shape),
            "rank": args.rank,
            "svd": {
                "q": args.rank,
                "niter": 2,
                "seed": 12345,
                "weight_relative_l2": svd_residual,
                "seconds": svd_seconds,
                "precision": "float32",
            },
            "activation_fit": {
                "steps": args.steps,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "history": history,
                "validation": projection_metrics(
                    fitted(validation), validation @ weight.t()
                ),
                "test": projection_metrics(fitted(test), test @ weight.t()),
            },
        }
        del fitted, left, right, weight
        torch.cuda.empty_cache()
    functional = {}
    for representation in ("svd", "fit"):
        functional[representation] = {
            split: evaluate_functional(
                (factors["gate"][representation][0], factors["gate"][representation][1]),
                (factors["up"][representation][0], factors["up"][representation][1]),
                inputs,
                teachers["gate"], teachers["up"], teachers["down"],
                args.batch_size,
            )
            for split, inputs in (("validation", validation), ("test", test))
        }
    result = {
        "schema": "m22i_fp_controls_v1",
        "layer": args.layer,
        "rank": args.rank,
        "representation": "arbitrary_fp32_rank_factor",
        "data_root": args.data_root,
        "rows": rows,
        "functional": functional,
        "peak_vram_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
    (out / "results.json").write_text(json.dumps(result, indent=2))
    print(out)


if __name__ == "__main__":
    main()
