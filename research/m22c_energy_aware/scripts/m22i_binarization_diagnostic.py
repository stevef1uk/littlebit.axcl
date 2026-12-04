#!/usr/bin/env python3
"""Post-training sign-binarization sensitivity for fitted FP32 factors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[3]


def teacher(branch, device):
    model = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"
    idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    key = f"model.layers.42.mlp.{branch}_proj.weight"
    with safe_open(str(model / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key).float().to(device)


def binary_factor(left, right, mode):
    def b(x, dim):
        return torch.sign(x) * x.abs().mean(dim=dim, keepdim=True).clamp_min(1e-12)
    return (b(left, 1) if mode in ("u", "both") else left,
            b(right, 1) if mode in ("v", "both") else right)


def metrics(pred, target):
    d = pred - target
    tok = d.norm(dim=-1) / target.norm(dim=-1).clamp_min(1e-12)
    return {"relative_l2": float(d.square().sum().div(target.square().sum()).sqrt()),
            "mean_token_error": float(tok.mean()),
            "p95_token_error": float(torch.quantile(tok, .95)),
            "cosine": float(F.cosine_similarity(pred, target, dim=-1).mean())}


@torch.no_grad()
def evaluate(g, u, x, gt, ut, dt, batch):
    hs, ht, fs, ft = [], [], [], []
    for xb in x.split(batch):
        gs = (xb @ g[1].t()) @ g[0].t()
        us = (xb @ u[1].t()) @ u[0].t()
        h = F.silu(gs) * us
        ht0 = F.silu(xb @ gt.t()) * (xb @ ut.t())
        hs.append(h); ht.append(ht0); fs.append(h @ dt.t()); ft.append(ht0 @ dt.t())
    return {"hidden": metrics(torch.cat(hs), torch.cat(ht)),
            "final_mlp": metrics(torch.cat(fs), torch.cat(ft))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()
    if not args.execute:
        raise SystemExit("Pass --execute.")
    device = torch.device("cuda:0")
    root = ROOT / args.root
    factors = {}
    for branch in ("gate", "up"):
        ck = torch.load(root / f"{branch}_activation_fit_rank3712.pt",
                        map_location=device, weights_only=True)
        factors[branch] = (ck["left"].float(), ck["right"].float())
    gt, ut, dt = teacher("gate", device), teacher("up", device), teacher("down", device)
    data = ROOT / args.data_root
    result = {"schema": "m22i_post_training_binarization_v1",
              "procedure": "per-row mean-absolute scale times sign; no QAT",
              "representations": {}}
    for mode in ("fp32_fp32", "binary_fp32", "fp32_binary", "binary_binary"):
        g = factors["gate"]; u = factors["up"]
        if mode == "binary_fp32":
            g, u = binary_factor(g[0], g[1], "u"), binary_factor(u[0], u[1], "u")
        elif mode == "fp32_binary":
            g, u = binary_factor(g[0], g[1], "v"), binary_factor(u[0], u[1], "v")
        elif mode == "binary_binary":
            g, u = binary_factor(g[0], g[1], "both"), binary_factor(u[0], u[1], "both")
        result["representations"][mode] = {}
        for split in ("validation", "test"):
            x = torch.load(data / f"{split}.pt", map_location=device, weights_only=True).float()
            result["representations"][mode][split] = evaluate(g, u, x, gt, ut, dt, args.batch_size)
    (ROOT / args.output).write_text(json.dumps(result, indent=2))
    print(ROOT / args.output)


if __name__ == "__main__":
    main()
