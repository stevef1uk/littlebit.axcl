#!/usr/bin/env python3
"""M22F dense down compensation from validation-selected joint checkpoints."""

from __future__ import annotations

import argparse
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
    model_root = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"
    index = json.loads(
        (model_root / "model.safetensors.index.json").read_text()
    )["weight_map"]
    key = f"model.layers.{layer}.mlp.{branch}_proj.weight"
    with safe_open(
        str(model_root / index[key]), framework="pt", device="cpu"
    ) as handle:
        return handle.get_tensor(key).float().to(device)


def branch_model(branch: dict, device: torch.device) -> nn.Module:
    latent = branch["latent_parameters"]
    module = nn.Linear(5120, 13824, bias=False, device="meta")
    module.__class__ = LittleBitLinear
    module.__quant_convert__(
        do_train=False, quant_func=STEBinary, split_dim=3712,
        eff_bit=None, residual=False, use_itq=False,
    )
    module = module.to_empty(device=device)
    for name in ("U", "V", "u1", "u2", "v1", "v2"):
        setattr(module, name, nn.Parameter(
            latent[name].to(device=device, dtype=torch.float32),
            requires_grad=False,
        ))
    state = branch["student"]
    for name in ("_eff_bit_target", "_split_dim_final", "_eff_bit_actual"):
        setattr(module, name, state[name].to(device))
    module.do_train = True
    module._binarized = False
    module.eval()
    return module


def metric(pred: torch.Tensor, target: torch.Tensor) -> dict:
    diff = pred - target
    token = diff.norm(dim=-1) / target.norm(dim=-1).clamp_min(1e-12)
    return {
        "relative_l2": float(
            diff.square().sum().div(target.square().sum()).sqrt()
        ),
        "mean_token_error": float(token.mean()),
        "p95_token_error": float(torch.quantile(token, .95)),
        "cosine": float(F.cosine_similarity(pred, target, dim=-1).mean()),
    }


def quantize_g32(weight: torch.Tensor) -> torch.Tensor:
    rows, cols = weight.shape
    assert cols % 32 == 0
    groups = weight.view(rows, cols // 32, 32)
    scale = torch.maximum(
        groups.amax(dim=-1) / 7.0,
        -groups.amin(dim=-1) / 8.0,
    ).clamp_min(1e-12)
    q = (groups / scale.unsqueeze(-1)).round().clamp(-8, 7)
    return (q * scale.unsqueeze(-1)).view_as(weight)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--config", choices=("A", "B", "C", "D"), required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--joint-root", default="research/m22c_energy_aware/results/m22f/joint")
    parser.add_argument("--joint-checkpoint", default=None)
    parser.add_argument("--layer", type=int, default=4)
    parser.add_argument("--data-root", default=None)
    args = parser.parse_args()
    if not args.execute:
        raise SystemExit("Pass --execute to run the bounded diagnostic.")
    device = torch.device("cuda:0")
    layer = args.layer
    checkpoint_path = (
        Path(args.joint_checkpoint)
        if args.joint_checkpoint
        else ROOT / args.joint_root / args.config / "checkpoint/best.pt"
    )
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    gate = branch_model(checkpoint["branches"]["gate"], device)
    up = branch_model(checkpoint["branches"]["up"], device)
    gate_teacher = teacher(layer, "gate", device)
    up_teacher = teacher(layer, "up", device)
    down_teacher = teacher(layer, "down", device)
    data_dir = (
        Path(args.data_root)
        if args.data_root
        else ROOT / f"training/activations/layer_{layer:02d}/real_coding_v1"
    )
    train = torch.load(data_dir / "train.pt", weights_only=True)
    validation = torch.load(data_dir / "validation.pt", weights_only=True)
    test = torch.load(data_dir / "test.pt", weights_only=True)
    out = ROOT / args.output_root
    out.mkdir(parents=True, exist_ok=False)
    eval_dir = out / "evaluation"
    eval_dir.mkdir()
    student = nn.Linear(13824, 5120, bias=False, device=device)
    with torch.no_grad():
        student.weight.copy_(down_teacher)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.0)
    generator = torch.Generator(device=device).manual_seed(12345)
    order = torch.randperm(len(train), generator=generator, device=device)
    cursor = 0
    history = []
    best_error = float("inf")

    def hidden(x: torch.Tensor) -> torch.Tensor:
        return F.silu(gate(x)) * up(x)

    @torch.no_grad()
    def evaluate(inputs: torch.Tensor) -> dict:
        student.eval()
        pred_rows, target_rows = [], []
        for xb_cpu in inputs.split(args.batch_size):
            xb = xb_cpu.to(device)
            h = hidden(xb)
            pred_rows.append(student(h).float().cpu())
            teacher_hidden = F.silu(xb @ gate_teacher.T) * (xb @ up_teacher.T)
            target_rows.append((teacher_hidden @ down_teacher.T).float().cpu())
        result = metric(torch.cat(pred_rows), torch.cat(target_rows))
        student.train()
        return result

    for step in range(1, args.steps + 1):
        if cursor + args.batch_size > len(train):
            order = torch.randperm(len(train), generator=generator, device=device)
            cursor = 0
        xb = train[order[cursor:cursor + args.batch_size].cpu()].to(device)
        cursor += args.batch_size
        with torch.no_grad():
            h = hidden(xb)
            teacher_hidden = F.silu(xb @ gate_teacher.T) * (xb @ up_teacher.T)
            target = teacher_hidden @ down_teacher.T
        optimizer.zero_grad(set_to_none=True)
        pred = student(h)
        loss = F.mse_loss(pred, target) / target.square().mean().clamp_min(1e-12)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        if step % 100 == 0:
            row = {"step": step, "validation": evaluate(validation)}
            history.append(row)
            if row["validation"]["relative_l2"] < best_error:
                best_error = row["validation"]["relative_l2"]
                torch.save({"step": step, "weight": student.weight.detach().cpu()},
                           out / "best_fp32.pt")
    torch.save({"step": args.steps, "weight": student.weight.detach().cpu()},
               out / "final_fp32.pt")
    (eval_dir / "history.json").write_text(json.dumps(history, indent=2))
    best = torch.load(out / "best_fp32.pt", weights_only=True)["weight"].to(device)
    int4 = quantize_g32(best)
    torch.save({"step": history[-1]["step"], "weight": int4.cpu()}, out / "best_int4_g32.pt")
    results = {
        "config": args.config,
        "best_step": history[-1]["step"],
        "validation_fp32": evaluate(validation),
        "test_fp32": evaluate(test),
    }
    with torch.no_grad():
        student.weight.copy_(int4)
    results["validation_int4_g32"] = evaluate(validation)
    results["test_int4_g32"] = evaluate(test)
    (eval_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(out)


if __name__ == "__main__":
    main()
