#!/usr/bin/env python3
"""Bounded M22K projection optimization diagnostic with STE telemetry."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[3]
import sys

sys.path.insert(0, str(ROOT / "LittleBit"))
from quantization.utils import quant_util  # noqa: F401
from quantization.functions import STEBinary
from quantization.modules.littlebit import LittleBitLinear
from quantization.utils.binary_packer import binary_packer, binary_unpacker


PARAMETER_NAMES = ("U", "V", "u1", "u2", "v1", "v2")
FACTOR_NAMES = ("U", "V")
SCALE_NAMES = ("u1", "u2", "v1", "v2")


def load_teacher(projection: str, device: torch.device) -> torch.Tensor:
    model = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"
    index = json.loads((model / "model.safetensors.index.json").read_text())
    key = f"model.layers.42.mlp.{projection}_proj.weight"
    with safe_open(
        str(model / index["weight_map"][key]), framework="pt", device="cpu"
    ) as handle:
        return handle.get_tensor(key).float().to(device)


def load_module(checkpoint: dict, device: torch.device) -> LittleBitLinear:
    module = nn.Linear(5120, 13824, bias=False, device="meta")
    module.__class__ = LittleBitLinear
    module.__quant_convert__(
        do_train=False,
        quant_func=STEBinary,
        split_dim=3712,
        eff_bit=None,
        residual=False,
        use_itq=False,
    )
    module = module.to_empty(device=device)
    for name in PARAMETER_NAMES:
        setattr(
            module,
            name,
            nn.Parameter(
                checkpoint["latent_parameters"][name].to(device=device),
                requires_grad=True,
            ),
        )
    for name in ("_eff_bit_target", "_split_dim_final", "_eff_bit_actual"):
        setattr(module, name, checkpoint["student"][name].to(device))
    module.do_train = True
    module._binarized = False
    module.train()
    return module


def binary_encoding_check(module: LittleBitLinear) -> dict:
    result = {"binarized_flag": bool(module._binarized), "factors": {}}
    for name in FACTOR_NAMES:
        signs = module.quantize(getattr(module, name).detach().float()).to(torch.int8)
        packed = binary_packer(signs.cpu())
        unpacked = binary_unpacker(packed, tuple(signs.shape))
        result["factors"][name] = {
            "values_are_binary": bool(torch.all((signs == -1) | (signs == 1))),
            "pack_unpack_exact": bool(torch.equal(unpacked, signs.cpu())),
            "packed_words": int(packed.numel()),
        }
    scales = {
        "u1": module.u1.detach(),
        "u2": module.u2.detach(),
        "v1": module.v1.detach(),
        "v2": module.v2.detach(),
    }
    result["scale_shapes"] = {name: list(value.shape) for name, value in scales.items()}
    result["effective_latent_scale_mean"] = float(
        (scales["v1"] * scales["u2"]).float().mean()
    )
    return result


def tensor_summary(value: torch.Tensor) -> dict:
    value = value.detach().float()
    abs_value = value.abs()
    flat = abs_value.reshape(-1)
    if flat.numel() > 1_000_000:
        stride = (flat.numel() + 999_999) // 1_000_000
        flat = flat[::stride]
    return {
        "mean": float(value.mean()),
        "std": float(value.std(unbiased=False)),
        "mean_abs": float(abs_value.mean()),
        "p95_abs": float(torch.quantile(flat, 0.95)),
        "zero_fraction": float((value == 0).float().mean()),
    }


def relative_l2(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float((pred - target).square().sum().div(
        target.square().sum().clamp_min(1e-12)
    ).sqrt())


@torch.no_grad()
def evaluate(module, inputs, target_weight, batch_size) -> dict:
    predictions, targets = [], []
    for part in inputs.split(batch_size):
        predictions.append(module(part).float().cpu())
        targets.append((part @ target_weight.t()).float().cpu())
    pred = torch.cat(predictions)
    target = torch.cat(targets)
    token_error = (pred - target).norm(dim=-1) / target.norm(dim=-1).clamp_min(1e-12)
    return {
        "relative_l2": relative_l2(pred, target),
        "mean_token_error": float(token_error.mean()),
        "p95_token_error": float(torch.quantile(token_error, 0.95)),
        "cosine": float(F.cosine_similarity(pred, target, dim=-1).mean()),
    }


def set_trainable(module: LittleBitLinear, mode: str, phase: int) -> list:
    for name in PARAMETER_NAMES:
        getattr(module, name).requires_grad_(True)
    if mode == "alternating":
        active = "U" if phase % 2 == 0 else "V"
        frozen = "V" if active == "U" else "U"
        getattr(module, frozen).requires_grad_(False)
    elif mode == "scale_only":
        for name in FACTOR_NAMES:
            getattr(module, name).requires_grad_(False)
    return [param for param in module.parameters() if param.requires_grad]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--mode", choices=("historical", "alternating", "scale_only"), required=True)
    parser.add_argument("--projection", choices=("gate", "up"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--phase-steps", type=int, default=100)
    args = parser.parse_args()
    if not args.execute or os.environ.get("M22C_AUTHORIZED") != "1":
        raise SystemExit("Pass --execute and set M22C_AUTHORIZED=1.")

    device = torch.device("cuda:0")
    out = ROOT / args.output_root
    out.mkdir(parents=True, exist_ok=False)
    data_root = ROOT / args.data_root
    train = torch.load(data_root / "train.pt", map_location=device, weights_only=True).float()
    validation = torch.load(
        data_root / "validation.pt", map_location=device, weights_only=True
    ).float()
    checkpoint = torch.load(
        ROOT / args.checkpoint, map_location="cpu", weights_only=True
    )
    module = load_module(checkpoint, device)
    target_weight = load_teacher(args.projection, device)
    encoding_initial = binary_encoding_check(module)
    optimizer = torch.optim.AdamW(module.parameters(), lr=args.lr, weight_decay=0.0)
    generator = torch.Generator(device=device).manual_seed(42)
    order = torch.randperm(len(train), device=device, generator=generator)
    cursor = 0
    previous_signs = {
        name: getattr(module, name).detach().sign().clone() for name in FACTOR_NAMES
    }
    previous_scales = {
        name: getattr(module, name).detach().clone() for name in SCALE_NAMES
    }
    history = []
    best_error = float("inf")
    best_state = None
    start_time = time.perf_counter()
    last_step_time = start_time

    for step in range(1, args.steps + 1):
        phase = ((step - 1) // args.phase_steps) if args.mode == "alternating" else 0
        trainable = set_trainable(module, args.mode, phase)
        if cursor + args.batch_size > len(train):
            order = torch.randperm(len(train), device=device, generator=generator)
            cursor = 0
        xb = train[order[cursor:cursor + args.batch_size]]
        cursor += args.batch_size
        target = xb @ target_weight.t()
        pred = module(xb)
        loss = pred.sub(target).square().mean() / target.square().mean().clamp_min(1e-12)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        pre_clip_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
        optimizer.step()

        now = time.perf_counter()
        row = {
            "step": step,
            "phase": phase,
            "loss": float(loss.detach()),
            "step_seconds": now - last_step_time,
            "elapsed_seconds": now - start_time,
            "pre_clip_grad_norm": pre_clip_norm,
            "gradient_was_clipped": pre_clip_norm > 1.0,
            "gradients": {},
            "sign_flips": {},
            "scale_changes": {},
        }
        for name in PARAMETER_NAMES:
            parameter = getattr(module, name)
            if parameter.grad is not None:
                row["gradients"][name] = tensor_summary(parameter.grad)
        for name in FACTOR_NAMES:
            signs = getattr(module, name).detach().sign()
            row["sign_flips"][name] = float(
                (signs != previous_signs[name]).float().mean()
            )
            previous_signs[name] = signs.clone()
        for name in SCALE_NAMES:
            value = getattr(module, name).detach()
            delta = value - previous_scales[name]
            row["scale_changes"][name] = {
                "relative_l2": relative_l2(value.float().cpu(), previous_scales[name].float().cpu()),
                "mean_abs_delta": float(delta.abs().mean()),
            }
            previous_scales[name] = value.clone()

        if step % args.sample_every == 0:
            with torch.no_grad():
                row["latent"] = {
                    name: tensor_summary(getattr(module, name))
                    for name in FACTOR_NAMES
                }
        if step % 100 == 0:
            row["validation"] = evaluate(
                module, validation, target_weight, args.batch_size
            )
            if row["validation"]["relative_l2"] < best_error:
                best_error = row["validation"]["relative_l2"]
                best_state = {
                    "schema": "m22k_ste_diagnostic_state_v1",
                    "mode": args.mode,
                    "projection": args.projection,
                    "step": step,
                    "student": {
                        name: value.detach().cpu().clone()
                        for name, value in module.named_buffers()
                    },
                    "latent_parameters": {
                        name: value.detach().cpu().clone()
                        for name, value in module.named_parameters()
                    },
                    "optimizer_state_restored": False,
                    "optimizer_reset_reason": "Historical optimizer state was not retained.",
                }
        history.append(row)
        last_step_time = now

    if best_state is None:
        raise RuntimeError("No validation checkpoint was produced.")
    encoding_final = binary_encoding_check(module)
    best_state["encoding_initial"] = encoding_initial
    best_state["encoding_final"] = encoding_final
    torch.save(best_state, out / "best_training.pt")
    (out / "history.json").write_text(json.dumps({
        "schema": "m22k_ste_diagnostic_history_v1",
        "mode": args.mode,
        "projection": args.projection,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "phase_steps": args.phase_steps,
        "optimizer_state_restored": False,
        "optimizer_reset_reason": "Historical optimizer state was not retained.",
        "encoding_initial": encoding_initial,
        "encoding_final": encoding_final,
        "best_step": best_state["step"],
        "best_validation_relative_l2": best_error,
        "total_seconds": time.perf_counter() - start_time,
        "history": history,
    }, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
