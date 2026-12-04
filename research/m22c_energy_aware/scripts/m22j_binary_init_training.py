#!/usr/bin/env python3
"""M22J layer-42 binary QAT initialization comparison."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[3]
import sys
sys.path.insert(0, str(ROOT / "LittleBit"))
from quantization.utils import quant_util  # noqa: F401
from quantization.functions import STEBinary
from quantization.modules.littlebit import LittleBitLinear


def teacher(device):
    model = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"
    idx = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    key = f"model.layers.42.mlp.{ARGS.projection}_proj.weight"
    with safe_open(str(model / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key).float().to(device)


def make_module(weight, device):
    m = nn.Linear(5120, 13824, bias=False, device=device)
    with torch.no_grad():
        m.weight.copy_(weight)
    m.__class__ = LittleBitLinear
    m.__quant_convert__(
        do_train=True, quant_func=STEBinary, eff_bit=1.0,
        residual=False, use_itq=ARGS.mode == "historical", itq_n_iter=10,
    )
    return m


def set_factor_init(module, left, right, balance):
    if balance:
        col = left.abs().mean(0).clamp_min(1e-12)
        row = right.abs().mean(1).clamp_min(1e-12)
        d = torch.sqrt(row / col).clamp(1e-3, 1e3)
        left, right = left * d.unsqueeze(0), right / d.unsqueeze(1)
    rotation_input = torch.cat((left, right.t()), dim=0)
    rotation = module._compute_itq_rotation(rotation_input, n_iter=10)
    left = left @ rotation
    right = rotation.t() @ right
    u1, u2 = module._rank_one_decompose(left.abs(), calc_device=left.device)
    v1, v2 = module._rank_one_decompose(right.abs(), calc_device=right.device)
    with torch.no_grad():
        module.U.copy_(left)
        module.V.copy_(right)
        module.u1.copy_(u1)
        module.u2.copy_(u2)
        module.v1.copy_(v1)
        module.v2.copy_(v2)
    module._binarized = False


def cpu_tree(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().clone()
    if isinstance(x, dict):
        return {k: cpu_tree(v) for k, v in x.items()}
    return copy.deepcopy(x)


def main():
    global ARGS
    p = argparse.ArgumentParser()
    p.add_argument("--execute", action="store_true")
    p.add_argument("--mode", choices=("historical", "activation_itq", "activation_balance"), required=True)
    p.add_argument("--projection", choices=("gate", "up"), required=True)
    p.add_argument("--fp-root", default=None)
    p.add_argument("--data-root", required=True)
    p.add_argument("--output-root", required=True)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    ARGS = p.parse_args()
    if not ARGS.execute or os.environ.get("M22C_AUTHORIZED") != "1":
        raise SystemExit("Pass --execute and set M22C_AUTHORIZED=1.")
    device = torch.device("cuda:0")
    out = ROOT / ARGS.output_root
    out.mkdir(parents=True, exist_ok=False)
    data = ROOT / ARGS.data_root
    train = torch.load(data / "train.pt", map_location=device, weights_only=True).float()
    val = torch.load(data / "validation.pt", map_location=device, weights_only=True).float()
    target_weight = teacher(device)
    module = make_module(target_weight, device)
    if ARGS.mode != "historical":
        fp = torch.load(
            ROOT / ARGS.fp_root / f"{ARGS.projection}_activation_fit_rank3712.pt",
            map_location=device, weights_only=True,
        )
        set_factor_init(module, fp["left"].float(), fp["right"].float(),
                        ARGS.mode == "activation_balance")
    optimizer = torch.optim.AdamW(module.parameters(), lr=ARGS.lr, weight_decay=0.0)
    order = torch.randperm(len(train), device=device,
                           generator=torch.Generator(device=device).manual_seed(42))
    cursor, history, best = 0, [], float("inf")
    best_state = None
    for step in range(1, ARGS.steps + 1):
        if cursor + ARGS.batch_size > len(train):
            order = torch.randperm(len(train), device=device,
                                   generator=torch.Generator(device=device).manual_seed(42 + step))
            cursor = 0
        xb = train[order[cursor:cursor + ARGS.batch_size]]
        cursor += ARGS.batch_size
        target = xb @ target_weight.t()
        pred = module(xb)
        loss = pred.sub(target).square().mean() / target.square().mean().clamp_min(1e-12)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0); optimizer.step()
        if step % 100 == 0:
            with torch.no_grad():
                pv, tv = [], []
                for part in val.split(ARGS.batch_size):
                    pv.append(module(part)); tv.append(part @ target_weight.t())
                diff = torch.cat(pv) - torch.cat(tv)
                rel = float(diff.square().sum().div(torch.cat(tv).square().sum()).sqrt())
            row = {"step": step, "loss": float(loss.detach()), "validation_relative_l2": rel}
            history.append(row)
            if rel < best:
                best = rel
                best_state = {
                    "schema": "m22j_binary_init_training_state_v1",
                    "mode": ARGS.mode, "projection": ARGS.projection,
                    "step": step, "student": cpu_tree({
                        k: v for k, v in module.named_buffers()
                    }),
                    "latent_parameters": cpu_tree({
                        k: v for k, v in module.named_parameters()
                    }),
                    "history": copy.deepcopy(history),
                }
    torch.save(best_state, out / "best_training.pt")
    (out / "history.json").write_text(json.dumps({
        "mode": ARGS.mode, "projection": ARGS.projection, "history": history,
        "best_step": best_state["step"], "best_validation_relative_l2": best,
    }, indent=2))
    print(out)


if __name__ == "__main__":
    main()
