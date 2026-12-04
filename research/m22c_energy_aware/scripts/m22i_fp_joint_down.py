#!/usr/bin/env python3
"""Matched FP32 factor joint functional optimization and down compensation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[3]


def teacher(branch, device):
    model = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"
    idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    key = f"model.layers.42.mlp.{branch}_proj.weight"
    with safe_open(str(model / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key).float().to(device)


class Factor(nn.Module):
    def __init__(self, path, device):
        super().__init__()
        ck = torch.load(path, map_location=device, weights_only=True)
        self.left = nn.Parameter(ck["left"].float())
        self.right = nn.Parameter(ck["right"].float())

    def forward(self, x):
        return (x @ self.right.t()) @ self.left.t()


def metrics(pred, target):
    d = pred - target
    tok = d.norm(dim=-1) / target.norm(dim=-1).clamp_min(1e-12)
    return {"relative_l2": float(d.square().sum().div(target.square().sum()).sqrt()),
            "mean_token_error": float(tok.mean()),
            "median_token_error": float(tok.median()),
            "p95_token_error": float(torch.quantile(tok, .95)),
            "p99_token_error": float(torch.quantile(tok, .99)),
            "cosine": float(F.cosine_similarity(pred, target, dim=-1).mean())}


@torch.no_grad()
def evaluate(gate, up, x, gt, ut, dt, batch):
    rows = {k: [] for k in ("hidden", "hidden_target", "final", "final_target")}
    gate.eval(); up.eval()
    for xb in x.split(batch):
        gs, us = gate(xb), up(xb)
        gt0, ut0 = xb @ gt.t(), xb @ ut.t()
        h, ht = F.silu(gs) * us, F.silu(gt0) * ut0
        rows["hidden"].append(h); rows["hidden_target"].append(ht)
        rows["final"].append(h @ dt.t()); rows["final_target"].append(ht @ dt.t())
    return {
        "hidden": metrics(torch.cat(rows["hidden"]), torch.cat(rows["hidden_target"])),
        "final_mlp": metrics(torch.cat(rows["final"]), torch.cat(rows["final_target"])),
    }


def quantize_g32(w):
    groups = w.view(w.shape[0], w.shape[1] // 32, 32)
    scale = torch.maximum(groups.amax(-1) / 7, -groups.amin(-1) / 8).clamp_min(1e-12)
    return ((groups / scale.unsqueeze(-1)).round().clamp(-8, 7) *
            scale.unsqueeze(-1)).view_as(w)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--execute", action="store_true")
    p.add_argument("--root", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--output-root", required=True)
    p.add_argument("--joint-steps", type=int, default=2000)
    p.add_argument("--down-steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()
    if not args.execute:
        raise SystemExit("Pass --execute.")
    if __import__("os").environ.get("M22C_AUTHORIZED") != "1":
        raise SystemExit("Set M22C_AUTHORIZED=1.")
    device = torch.device("cuda:0")
    out = ROOT / args.output_root
    out.mkdir(parents=True, exist_ok=False)
    data = ROOT / args.data_root
    train = torch.load(data / "train.pt", map_location=device, weights_only=True).float()
    val = torch.load(data / "validation.pt", map_location=device, weights_only=True).float()
    test = torch.load(data / "test.pt", map_location=device, weights_only=True).float()
    gt, ut, dt = teacher("gate", device), teacher("up", device), teacher("down", device)
    root = ROOT / args.root
    gate = Factor(root / "gate_activation_fit_rank3712.pt", device)
    up = Factor(root / "up_activation_fit_rank3712.pt", device)
    opt = torch.optim.AdamW(list(gate.parameters()) + list(up.parameters()),
                            lr=1e-5, weight_decay=0.0)
    order = torch.randperm(len(train), device=device,
                           generator=torch.Generator(device=device).manual_seed(42))
    cursor = 0
    history = []
    best = float("inf")
    best_state = None
    start = time.time()
    for step in range(1, args.joint_steps + 1):
        if cursor + args.batch_size > len(train):
            order = torch.randperm(len(train), device=device,
                                   generator=torch.Generator(device=device).manual_seed(42 + step))
            cursor = 0
        xb = train[order[cursor:cursor + args.batch_size]]
        cursor += args.batch_size
        gt0, ut0 = xb @ gt.t(), xb @ ut.t()
        gs, us = gate(xb), up(xb)
        ht, hs = F.silu(gt0) * ut0, F.silu(gs) * us
        loss = ((hs - ht).square().mean() / ht.square().mean().clamp_min(1e-12)
                + .01 * (gs - gt0).square().mean() / gt0.square().mean().clamp_min(1e-12)
                + .01 * (us - ut0).square().mean() / ut0.square().mean().clamp_min(1e-12))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(gate.parameters()) + list(up.parameters()), 1.0)
        opt.step()
        if step % 100 == 0:
            row = {"step": step, "validation": evaluate(gate, up, val, gt, ut, dt, args.batch_size)}
            history.append(row)
            err = row["validation"]["hidden"]["relative_l2"]
            if err < best:
                best = err
                best_state = {"gate": {"left": gate.left.detach().cpu(), "right": gate.right.detach().cpu()},
                              "up": {"left": up.left.detach().cpu(), "right": up.right.detach().cpu()},
                              "step": step}
    torch.save(best_state, out / "best_joint_factors.pt")
    torch.save({"gate": {"left": gate.left.detach().cpu(), "right": gate.right.detach().cpu()},
                "up": {"left": up.left.detach().cpu(), "right": up.right.detach().cpu()},
                "step": args.joint_steps}, out / "final_joint_factors.pt")
    gate.left.data.copy_(best_state["gate"]["left"].to(device)); gate.right.data.copy_(best_state["gate"]["right"].to(device))
    up.left.data.copy_(best_state["up"]["left"].to(device)); up.right.data.copy_(best_state["up"]["right"].to(device))
    down = nn.Linear(13824, 5120, bias=False, device=device)
    down.weight.data.copy_(dt)
    @torch.no_grad()
    def eval_down(module, inputs):
        pred, target = [], []
        for xb in inputs.split(args.batch_size):
            h = F.silu(gate(xb)) * up(xb)
            ht = (F.silu(xb @ gt.t()) * (xb @ ut.t())) @ dt.t()
            pred.append(module(h)); target.append(ht)
        return metrics(torch.cat(pred), torch.cat(target))
    down_opt = torch.optim.AdamW(down.parameters(), lr=1e-4, weight_decay=0.0)
    down_history = []; best_down = float("inf"); best_weight = None
    for step in range(1, args.down_steps + 1):
        if cursor + args.batch_size > len(train):
            order = torch.randperm(len(train), device=device,
                                   generator=torch.Generator(device=device).manual_seed(10000 + step))
            cursor = 0
        xb = train[order[cursor:cursor + args.batch_size]]; cursor += args.batch_size
        with torch.no_grad():
            h = F.silu(gate(xb)) * up(xb)
            target = (F.silu(xb @ gt.t()) * (xb @ ut.t())) @ dt.t()
        pred = down(h)
        loss = pred.sub(target).square().mean() / target.square().mean().clamp_min(1e-12)
        down_opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(down.parameters(), 1.0); down_opt.step()
        if step % 100 == 0:
            row = {"step": step, "validation": eval_down(down, val)}
            down_history.append(row)
            if row["validation"]["relative_l2"] < best_down:
                best_down = row["validation"]["relative_l2"]; best_weight = down.weight.detach().cpu().clone()
    torch.save({"weight": best_weight}, out / "best_down_fp32.pt")
    down.weight.data.copy_(best_weight.to(device))
    fp32 = {"validation": eval_down(down, val), "test": eval_down(down, test)}
    down.weight.data.copy_(quantize_g32(best_weight.to(device)))
    int4 = {"validation": eval_down(down, val), "test": eval_down(down, test)}
    (out / "results.json").write_text(json.dumps({
        "schema": "m22i_fp_joint_down_v1", "layer": 42, "rank": 3712,
        "joint_steps": args.joint_steps, "down_steps": args.down_steps,
        "joint_history": history, "down_history": down_history,
        "best_joint_step": best_state["step"], "best_down_step": down_history[-1]["step"],
        "fp32_down": fp32, "int4_g32_down": int4,
        "elapsed_seconds": time.time() - start,
        "peak_vram_mib": torch.cuda.max_memory_allocated() / 2**20,
    }, indent=2))
    print(out)


if __name__ == "__main__":
    main()
