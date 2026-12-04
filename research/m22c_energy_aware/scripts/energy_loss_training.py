"""Executable energy-aware QAT variants based on the V1 LittleBit trainer."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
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
from guards import guard


def metrics(pred: torch.Tensor, target: torch.Tensor) -> dict:
    diff = pred - target
    token = diff.norm(dim=-1) / target.norm(dim=-1).clamp_min(1e-12)
    return {
        "relative_error": float(diff.square().sum().div(
            target.square().sum().clamp_min(1e-30)).sqrt()),
        "mean_token_error": float(token.mean()),
        "median_token_error": float(token.median()),
        "token_rms_error": float(token.square().mean().sqrt()),
        "p95_token_error": float(torch.quantile(token, .95)),
        "p99_token_error": float(torch.quantile(token, .99)),
        "cosine": float(F.cosine_similarity(pred, target, dim=-1).mean()),
    }


def loss_for(pred: torch.Tensor, target: torch.Tensor, mode: str,
             global_weight: float, cosine_weight: float) -> torch.Tensor:
    global_loss = F.mse_loss(pred.float(), target.float()) / target.square().mean().clamp_min(1e-12)
    token_denom = target.square().sum(dim=-1).clamp_min(1e-12)
    token_loss = ((pred.float() - target.float()).square().sum(dim=-1) / token_denom).mean()
    cosine_loss = (1 - F.cosine_similarity(pred.float(), target.float(), dim=-1)).mean()
    if mode == "v1_global":
        return global_loss
    if mode == "token_normalized":
        return token_loss
    if mode == "combined":
        return global_weight * global_loss + (1 - global_weight) * token_loss
    if mode == "combined_cosine":
        return global_weight * global_loss + (1 - global_weight) * token_loss + cosine_weight * cosine_loss
    raise ValueError(mode)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--layer", type=int, choices=(4, 5, 6, 42), required=True)
    parser.add_argument("--projection", choices=("gate", "up"), required=True)
    parser.add_argument("--mode", choices=("v1_global", "token_normalized", "combined", "combined_cosine"),
                        required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--global-weight", type=float, default=.5)
    parser.add_argument("--cosine-weight", type=float, default=.1)
    parser.add_argument("--validate-every", type=int, default=100)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--data-root", default=None)
    args = parser.parse_args()
    guard(args, min_mem_gib=4.0)
    if os.environ.get("CUDA_VISIBLE_DEVICES") in ("", None):
        raise SystemExit("energy-aware training requires an explicitly selected GPU")
    if args.steps % args.validate_every:
        raise SystemExit("--steps must be divisible by --validate-every")

    device = torch.device("cuda:0")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    model_root = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"
    key = f"model.layers.{args.layer}.mlp.{args.projection}_proj.weight"
    index = json.loads((model_root / "model.safetensors.index.json").read_text())
    with safe_open(str(model_root / index["weight_map"][key]), framework="pt", device="cpu") as f:
        teacher_weight = f.get_tensor(key).to(device=device, dtype=torch.float32)

    student = nn.Linear(teacher_weight.shape[1], teacher_weight.shape[0],
                        bias=False, device=device)
    with torch.no_grad():
        student.weight.copy_(teacher_weight)
    student.__class__ = LittleBitLinear
    with torch.no_grad():
        student.__quant_convert__(do_train=True, quant_func=STEBinary,
                                  eff_bit=1.0, residual=False, use_itq=True,
                                  itq_n_iter=10)
    params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    data_dir = (
        Path(args.data_root)
        if args.data_root
        else ROOT / f"training/activations/layer_{args.layer:02d}/real_coding_v1"
    )
    x_train = torch.load(data_dir / "train.pt", weights_only=True).to(device)
    x_val = torch.load(data_dir / "validation.pt", weights_only=True).to(device)
    train_rng = torch.Generator(device=device).manual_seed(12345)
    order = torch.randperm(len(x_train), generator=train_rng, device=device)
    cursor, history, best = 0, [], None

    def cpu_tree(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {key: cpu_tree(item) for key, item in value.items()}
        if isinstance(value, list):
            return [cpu_tree(item) for item in value]
        if isinstance(value, tuple):
            return tuple(cpu_tree(item) for item in value)
        return copy.deepcopy(value)

    def save_training_checkpoint(filename: str, step: int, metrics_row: dict) -> None:
        torch.save({
            "schema": "m22d_energy_aware_training_state_v2",
            "step": step,
            "layer": args.layer,
            "projection": args.projection,
            "configuration": vars(args),
            "student": cpu_tree(student.state_dict()),
            "latent_parameters": {
                name: parameter.detach().cpu().clone()
                for name, parameter in student.named_parameters()
            },
            "optimizer": cpu_tree(optimizer.state_dict()),
            "training_state": {
                "cursor": cursor,
                "order": order.detach().cpu().clone(),
                "train_rng_state": train_rng.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_states": torch.cuda.get_rng_state_all(),
                "best": copy.deepcopy(best),
                "history": copy.deepcopy(history),
                "metrics": copy.deepcopy(metrics_row),
            },
        }, out_dir / filename)
    out_dir = (
        Path(args.output_root)
        if args.output_root
        else ROOT / "research/m22c_energy_aware/results" / (
            f"training/layer_{args.layer:02d}_{args.projection}_{args.mode}"
        )
    )
    out_dir.mkdir(parents=True, exist_ok=False)

    @torch.no_grad()
    def validate(step: int) -> dict:
        squared_error = teacher_energy = cosine_sum = 0.0
        token_errors = []
        student.eval()
        for xb in x_val.split(args.batch_size):
            pred = student(xb).float()
            target = xb @ teacher_weight.T
            diff = pred - target
            squared_error += diff.square().sum().item()
            teacher_energy += target.square().sum().item()
            cosine_sum += F.cosine_similarity(pred, target, dim=-1).sum().item()
            token_errors.append(
                diff.norm(dim=-1) / target.norm(dim=-1).clamp_min(1e-12)
            )
        student.train()
        token = torch.cat(token_errors)
        row = {"step": step, "metrics": {
            "relative_error": (squared_error / max(teacher_energy, 1e-30)) ** 0.5,
            "mean_token_error": float(token.mean()),
            "median_token_error": float(token.median()),
            "token_rms_error": float(token.square().mean().sqrt()),
            "p90_token_error": float(torch.quantile(token, .90)),
            "p95_token_error": float(torch.quantile(token, .95)),
            "p99_token_error": float(torch.quantile(token, .99)),
            "cosine": cosine_sum / len(x_val),
        }}
        return row

    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        if cursor + args.batch_size > len(x_train):
            order = torch.randperm(len(x_train), generator=train_rng, device=device)
            cursor = 0
        xb = x_train[order[cursor:cursor + args.batch_size]]
        cursor += args.batch_size
        target = xb @ teacher_weight.T
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(student(xb), target, args.mode, args.global_weight, args.cosine_weight)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(grad):
            raise RuntimeError(f"non-finite gradient at step {step}")
        optimizer.step()
        if step % args.validate_every == 0:
            row = validate(step)
            history.append(row)
            m = row["metrics"]
            score = m["relative_error"] if args.mode == "v1_global" else (
                m["relative_error"] + m["mean_token_error"] + (1 - m["cosine"])
            )
            if best is None or score < best["score"]:
                best = {"score": score, "step": step}
                torch.save({"student": student.state_dict(), "configuration": vars(args),
                            "metrics": m}, out_dir / "best.pt")
                save_training_checkpoint("best_training.pt", step, m)
    final_metrics = history[-1]["metrics"] if history else None
    torch.save({"student": student.state_dict(), "configuration": vars(args),
                "metrics": final_metrics}, out_dir / "final.pt")
    save_training_checkpoint("final_training.pt", args.steps, final_metrics)
    (out_dir / "history.json").write_text(json.dumps({
        "schema": "m22d_energy_aware_qat_v1", "history": history,
        "best": best, "seconds": time.perf_counter() - start
    }, indent=2))
    print(out_dir)


if __name__ == "__main__":
    main()
