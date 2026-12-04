#!/usr/bin/env python3
"""Independent historical-ITQ binary projection screening at a chosen rank."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "LittleBit"))
from quantization.utils import quant_util  # noqa: F401
from quantization.functions import STEBinary
from quantization.modules.littlebit import LittleBitLinear
from quantization.utils.binary_packer import binary_packer, binary_unpacker

HIDDEN = 5120
INTERMEDIATE = 13824


class BinaryProjection(nn.Module):
    def __init__(self, checkpoint: dict[str, torch.Tensor], device: torch.device):
        super().__init__()
        for name in ("U", "V", "u1", "u2", "v1", "v2"):
            self.register_parameter(
                name,
                nn.Parameter(checkpoint[name].to(device=device, dtype=torch.float32)),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        uq = STEBinary(self.U)
        vq = STEBinary(self.V)
        return ((((x * self.v2) @ vq.t()) *
                 (self.v1 * self.u2)) @ uq.t()) * self.u1


def teacher_weight(projection: str, device: torch.device) -> torch.Tensor:
    model = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"
    index = json.loads((model / "model.safetensors.index.json").read_text())
    key = f"model.layers.42.mlp.{projection}_proj.weight"
    with safe_open(str(model / index["weight_map"][key]), framework="pt", device="cpu") as handle:
        return handle.get_tensor(key).float().to(device)


def init_binary(weight: torch.Tensor, rank: int, device: torch.device) -> BinaryProjection:
    base = nn.Linear(HIDDEN, INTERMEDIATE, bias=False, device=device)
    with torch.no_grad():
        base.weight.copy_(weight)
    base.__class__ = LittleBitLinear
    base.__quant_convert__(
        do_train=True,
        quant_func=STEBinary,
        split_dim=rank,
        eff_bit=None,
        residual=False,
        use_itq=True,
        itq_n_iter=10,
    )
    return BinaryProjection({
        name: getattr(base, name).detach().clone()
        for name in ("U", "V", "u1", "u2", "v1", "v2")
    }, device)


def metric(pred: torch.Tensor, target: torch.Tensor) -> dict:
    diff = pred - target
    token = diff.norm(dim=-1) / target.norm(dim=-1).clamp_min(1e-12)
    return {
        "relative_l2": float(diff.square().sum().div(target.square().sum()).sqrt()),
        "mean_token_error": float(token.mean()),
        "p95_token_error": float(torch.quantile(token, 0.95)),
        "cosine": float(F.cosine_similarity(pred, target, dim=-1).mean()),
    }


def export(model: BinaryProjection, out: Path, rank: int) -> dict:
    with torch.no_grad():
        us = STEBinary(model.U).to(torch.int8).cpu()
        vs = STEBinary(model.V).to(torch.int8).cpu()
        up = binary_packer(us)
        vp = binary_packer(vs)
        if not torch.equal(binary_unpacker(up, tuple(us.shape)), us):
            raise AssertionError("U binary round-trip failed")
        if not torch.equal(binary_unpacker(vp, tuple(vs.shape)), vs):
            raise AssertionError("V binary round-trip failed")
        arrays = {
            "U_packed": up.numpy(),
            "V_packed": vp.numpy(),
            "u1": model.u1.detach().cpu().numpy(),
            "u2": model.u2.detach().cpu().numpy(),
            "v1": model.v1.detach().cpu().numpy(),
            "v2": model.v2.detach().cpu().numpy(),
        }
    expected = (
        4 * INTERMEDIATE * math.ceil(rank / 32)
        + 4 * rank * math.ceil(HIDDEN / 32)
        + 4 * (INTERMEDIATE + HIDDEN + 2 * rank)
    )
    payload = sum(value.nbytes for value in arrays.values())
    if payload != expected:
        raise AssertionError(f"payload mismatch: {payload} != {expected}")
    np.savez(out / "weights.npz", **arrays)
    return {
        "payload_bytes": payload,
        "npz_bytes": (out / "weights.npz").stat().st_size,
        "expected_payload_bytes": expected,
        "shapes": {name: list(value.shape) for name, value in arrays.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--projection", choices=("gate", "up"), required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--sample-every", type=int, default=50)
    args = parser.parse_args()
    if not args.execute or os.environ.get("M22C_AUTHORIZED") != "1":
        raise SystemExit("Pass --execute and set M22C_AUTHORIZED=1.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.rank % 32:
        raise ValueError("rank must be aligned to 32")

    device = torch.device("cuda:0")
    out = ROOT / args.output_root
    out.mkdir(parents=True, exist_ok=False)
    data = ROOT / args.data_root
    train = torch.load(data / "train.pt", map_location=device, weights_only=True).float()
    validation = torch.load(data / "validation.pt", map_location=device, weights_only=True).float()
    test = torch.load(data / "test.pt", map_location=device, weights_only=True).float()
    target = teacher_weight(args.projection, device)
    model = init_binary(target, args.rank, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    generator = torch.Generator(device=device).manual_seed(42)
    order = torch.randperm(len(train), device=device, generator=generator)
    cursor = 0
    history = []
    best = float("inf")
    best_state = None
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        if cursor + args.batch_size > len(train):
            generator = torch.Generator(device=device).manual_seed(42 + step)
            order = torch.randperm(len(train), device=device, generator=generator)
            cursor = 0
        xb = train[order[cursor:cursor + args.batch_size]]
        cursor += args.batch_size
        target_batch = xb @ target.t()
        pred = model(xb)
        loss = pred.sub(target_batch).square().mean() / target_batch.square().mean().clamp_min(1e-12)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        optimizer.step()
        if step % args.sample_every == 0:
            row = {
                "step": step,
                "loss": float(loss.detach()),
                "pre_clip_grad_norm": grad_norm,
                "validation": metric(model(validation), validation @ target.t()),
            }
            history.append(row)
            if row["validation"]["relative_l2"] < best:
                best = row["validation"]["relative_l2"]
                best_state = {
                    "step": step,
                    "latent": {
                        name: getattr(model, name).detach().cpu()
                        for name in ("U", "V", "u1", "u2", "v1", "v2")
                    },
                }
    if best_state is None:
        raise RuntimeError("No validation checkpoint produced")
    for name, value in best_state["latent"].items():
        getattr(model, name).data.copy_(value.to(device))
    export_info = export(model, out, args.rank)
    metrics = {
        "validation": metric(model(validation), validation @ target.t()),
        "test": metric(model(test), test @ target.t()),
    }
    torch.save({"schema": "m22l_binary_rank_training_v1", "projection": args.projection,
                "rank": args.rank, **best_state}, out / "best_training.pt")
    elapsed = time.perf_counter() - start
    (out / "history.json").write_text(json.dumps({
        "schema": "m22l_binary_rank_history_v1",
        "projection": args.projection,
        "layer": 42,
        "rank": args.rank,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "initialization": "historical Joint-ITQ, 10 iterations",
        "best_step": best_state["step"],
        "best_validation_relative_l2": best,
        "elapsed_seconds": elapsed,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "metrics": metrics,
        "export": export_info,
        "history": history,
    }, indent=2) + "\n")
    print(json.dumps({"output": str(out), "metrics": metrics, "export": export_info}, indent=2))


if __name__ == "__main__":
    main()
