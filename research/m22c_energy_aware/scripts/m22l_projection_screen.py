#!/usr/bin/env python3
"""M22L isolated binary-U / symmetric-2-bit-V projection screening."""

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
from quantization.functions import STEBinary
from quantization.utils import quant_util  # noqa: F401
from quantization.modules.littlebit import LittleBitLinear
from quantization.utils.binary_packer import binary_packer, binary_unpacker

RANK = 2912
HIDDEN = 5120
INTERMEDIATE = 13824
CODEBOOK = torch.tensor((-3.0, -1.0, 1.0, 3.0))


class STEFourLevel(torch.autograd.Function):
    """Nearest symmetric four-level quantization with a bounded STE."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        codebook = CODEBOOK.to(device=x.device, dtype=x.dtype)
        indices = (x.unsqueeze(-1) - codebook).abs().argmin(dim=-1)
        return codebook[indices]

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return grad_output * ((x > -3.0) & (x < 3.0))


def quant2(x):
    return STEFourLevel.apply(x)


class MixedProjection(nn.Module):
    def __init__(self, checkpoint, device):
        super().__init__()
        for name in ("U", "V", "u1", "u2", "v1", "v2"):
            self.register_parameter(
                name,
                nn.Parameter(
                    checkpoint[name].to(device=device, dtype=torch.float32),
                    requires_grad=True,
                ),
            )

    def forward(self, x):
        uq = STEBinary(self.U)
        vq = quant2(self.V)
        return ((((x * self.v2) @ vq.t()) * (self.v1 * self.u2)) @ uq.t()) * self.u1


def teacher_weight(projection, device):
    model = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"
    index = json.loads((model / "model.safetensors.index.json").read_text())
    key = f"model.layers.42.mlp.{projection}_proj.weight"
    with safe_open(
        str(model / index["weight_map"][key]), framework="pt", device="cpu"
    ) as handle:
        return handle.get_tensor(key).float().to(device)


def init_mixed(weight, device):
    base = nn.Linear(HIDDEN, INTERMEDIATE, bias=False, device=device)
    with torch.no_grad():
        base.weight.copy_(weight)
    base.__class__ = LittleBitLinear
    base.__quant_convert__(
        do_train=True,
        quant_func=STEBinary,
        split_dim=RANK,
        eff_bit=None,
        residual=False,
        use_itq=True,
        itq_n_iter=10,
    )
    return MixedProjection(
        {
            name: getattr(base, name).detach().clone()
            for name in ("U", "V", "u1", "u2", "v1", "v2")
        },
        device,
    )


def metric(pred, target):
    diff = pred - target
    token = diff.norm(dim=-1) / target.norm(dim=-1).clamp_min(1e-12)
    cosine = F.cosine_similarity(pred, target, dim=-1)
    return {
        "relative_l2": float(diff.square().sum().div(target.square().sum()).sqrt()),
        "mean_token_error": float(token.mean()),
        "p50_token_error": float(torch.quantile(token, 0.50)),
        "p95_token_error": float(torch.quantile(token, 0.95)),
        "p99_token_error": float(torch.quantile(token, 0.99)),
        "cosine": float(cosine.mean()),
        "energy_quantiles": {
            "p50": float(torch.quantile(target.norm(dim=-1), 0.50)),
            "p95": float(torch.quantile(target.norm(dim=-1), 0.95)),
            "p99": float(torch.quantile(target.norm(dim=-1), 0.99)),
        },
    }


@torch.no_grad()
def evaluate(model, rows, target_weight, batch_size):
    predictions, targets = [], []
    for part in rows.split(batch_size):
        predictions.append(model(part).float().cpu())
        targets.append((part @ target_weight.t()).float().cpu())
    return metric(torch.cat(predictions), torch.cat(targets))


def pack_2bit(values):
    values = values.float()
    if values.ndim != 2:
        raise ValueError(f"expected a matrix, got {tuple(values.shape)}")
    distances = (values.unsqueeze(-1) - CODEBOOK).abs()
    codes = distances.argmin(dim=-1).to(torch.uint8)
    rows, cols = codes.shape
    words = (cols + 3) // 4
    padded = torch.full((rows, words * 4), 3, dtype=torch.uint8)
    padded[:, :cols] = codes
    shifts = torch.tensor((0, 2, 4, 6), dtype=torch.uint8)
    return (
        (padded.reshape(rows, words, 4) << shifts)
        .sum(dim=-1)
        .to(torch.uint8)
        .contiguous()
    )


def unpack_2bit(packed, shape):
    rows, cols = shape
    shifts = torch.tensor((0, 2, 4, 6), dtype=torch.uint8)
    codes = ((packed.unsqueeze(-1) >> shifts) & 3).reshape(rows, -1)[:, :cols]
    return CODEBOOK[codes.long()]


def exhaustive_pack_check():
    packed_bytes = torch.arange(256, dtype=torch.uint8)
    shifts = torch.tensor((0, 2, 4, 6), dtype=torch.uint8)
    codes = ((packed_bytes.unsqueeze(-1) >> shifts) & 3)
    values = CODEBOOK[codes.long()]
    packed = pack_2bit(values)
    restored = unpack_2bit(packed, values.shape)
    if not torch.equal(restored, values):
        raise AssertionError("2-bit exhaustive codeword round-trip failed")
    return {"codewords": 256, "status": "exact"}


def decoded_forward(x, arrays):
    u_shape = (INTERMEDIATE, RANK)
    v_shape = (RANK, HIDDEN)
    up = torch.from_numpy(arrays["U_packed"])
    vp = torch.from_numpy(arrays["V_2bit_packed"])
    u = binary_unpacker(up, u_shape).float()
    v = unpack_2bit(vp, v_shape).float()
    u1 = torch.from_numpy(arrays["u1"]).float()
    u2 = torch.from_numpy(arrays["u2"]).float()
    v1 = torch.from_numpy(arrays["v1"]).float()
    v2 = torch.from_numpy(arrays["v2"]).float()
    return ((((x * v2) @ v.t()) * (v1 * u2)) @ u.t()) * u1


def export_check(model, out, check_rows):
    with torch.no_grad():
        us = STEBinary(model.U).to(torch.int8).cpu()
        vs = quant2(model.V).cpu()
        if tuple(us.shape) != (INTERMEDIATE, RANK):
            raise AssertionError(f"unexpected U shape: {tuple(us.shape)}")
        if tuple(vs.shape) != (RANK, HIDDEN):
            raise AssertionError(f"unexpected V shape: {tuple(vs.shape)}")
        up = binary_packer(us)
        u_round = binary_unpacker(up, tuple(us.shape))
        vp = pack_2bit(vs)
        v_round = unpack_2bit(vp, tuple(vs.shape))
        arrays = {
            "U_packed": up.numpy(),
            "V_2bit_packed": vp.numpy(),
            "u1": model.u1.detach().cpu().numpy(),
            "u2": model.u2.detach().cpu().numpy(),
            "v1": model.v1.detach().cpu().numpy(),
            "v2": model.v2.detach().cpu().numpy(),
        }
    if not torch.equal(u_round, us):
        raise AssertionError("binary U round-trip failed")
    if not torch.equal(v_round, vs):
        raise AssertionError("2-bit V round-trip failed")
    component_bytes = {
        "U_packed": arrays["U_packed"].nbytes,
        "V_2bit_packed": arrays["V_2bit_packed"].nbytes,
        "scales": sum(arrays[name].nbytes for name in ("u1", "u2", "v1", "v2")),
    }
    expected_components = {
        "U_packed": 4 * INTERMEDIATE * math.ceil(RANK / 32),
        "V_2bit_packed": RANK * math.ceil(HIDDEN / 4),
        "scales": 4 * (INTERMEDIATE + HIDDEN + 2 * RANK),
    }
    if component_bytes != expected_components:
        raise AssertionError(
            f"payload components mismatch: {component_bytes} != {expected_components}"
        )
    raw_payload = sum(component_bytes.values())
    np.savez(out / "weights.npz", **arrays)
    with np.load(out / "weights.npz", allow_pickle=False) as saved:
        if any(not np.array_equal(saved[name], value) for name, value in arrays.items()):
            raise AssertionError("NPZ round-trip failed")
    with torch.no_grad():
        reference = model(check_rows.to(next(model.parameters()).device)).float().cpu()
    decoded = decoded_forward(check_rows.cpu(), arrays)
    decode_error = metric(decoded, reference)
    manifest = {
        "schema": "m22l_binary_u_2bit_v_v2",
        "rank": RANK,
        "codebook": [-3.0, -1.0, 1.0, 3.0],
        "surrogate": "identity_gradient_for_-3<x<3_else_zero",
        "packing": "four_lsb_first_2bit_symbols_per_byte",
        "padding_code": 3,
        "scale_dtype": "float32",
        "payload_bytes": raw_payload,
        "npz_bytes": (out / "weights.npz").stat().st_size,
        "arrays": {
            name: {"shape": list(value.shape), "bytes": value.nbytes}
            for name, value in arrays.items()
        },
        "exhaustive_pack_check": exhaustive_pack_check(),
        "decoded_forward_metric": decode_error,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--projection", choices=("gate", "up"), required=True)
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
        raise RuntimeError("CUDA is required for the authorized M22L run")
    device = torch.device("cuda:0")
    out = ROOT / args.output_root
    out.mkdir(parents=True, exist_ok=False)
    data = ROOT / args.data_root
    train = torch.load(data / "train.pt", map_location=device, weights_only=True).float()
    validation = torch.load(data / "validation.pt", map_location=device, weights_only=True).float()
    test_path = data / "test.pt"
    test = torch.load(test_path, map_location=device, weights_only=True).float() if test_path.exists() else None
    target = teacher_weight(args.projection, device)
    model = init_mixed(target, device)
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
        xb = train[order[cursor : cursor + args.batch_size]]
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
                "validation": evaluate(model, validation, target, args.batch_size),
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
    check_rows = validation[: min(8, len(validation))].detach().cpu()
    export = export_check(model, out, check_rows)
    metrics = {
        "validation": evaluate(model, validation, target, args.batch_size),
        "test": evaluate(model, test, target, args.batch_size) if test is not None else None,
    }
    torch.save(
        {"schema": "m22l_binary_u_2bit_v_training_v2", **best_state},
        out / "best_training.pt",
    )
    elapsed = time.perf_counter() - start
    (out / "history.json").write_text(
        json.dumps(
            {
                "schema": "m22l_binary_u_2bit_v_history_v2",
                "projection": args.projection,
                "layer": 42,
                "rank": RANK,
                "steps": args.steps,
                "batch_size": args.batch_size,
                "learning_rate": args.lr,
                "best_step": best_state["step"],
                "best_validation_relative_l2": best,
                "elapsed_seconds": elapsed,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "metrics": metrics,
                "export": export,
                "history": history,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps({"output": str(out), "metrics": metrics, "export": export}, indent=2))


if __name__ == "__main__":
    main()
