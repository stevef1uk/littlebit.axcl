#!/usr/bin/env python3
"""Evaluate retained layer-42 continuous latent projection checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "LittleBit"))
from quantization.utils import quant_util  # noqa: F401
from quantization.functions import STEBinary
from quantization.modules.littlebit import LittleBitLinear


def teacher(layer: int, branch: str, device: torch.device) -> torch.Tensor:
    model = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    key = f"model.layers.{layer}.mlp.{branch}_proj.weight"
    with safe_open(str(model / index[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key).float().to(device)


def load_latent(path: Path, device: torch.device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = torch.nn.Linear(5120, 13824, bias=False, device="meta")
    m.__class__ = LittleBitLinear
    m.__quant_convert__(
        do_train=False, quant_func=STEBinary, split_dim=3712,
        eff_bit=None, residual=False, use_itq=False,
    )
    m = m.to_empty(device=device)
    for name in ("U", "V", "u1", "u2", "v1", "v2"):
        setattr(m, name, torch.nn.Parameter(
            ck["latent_parameters"][name].to(device=device, dtype=torch.float32),
            requires_grad=False,
        ))
    for name in ("_eff_bit_target", "_split_dim_final", "_eff_bit_actual"):
        setattr(m, name, ck["student"][name].to(device))
    m.do_train = True
    m._binarized = False
    m.eval()
    return m


def metrics(pred, target):
    diff = pred - target
    tok = diff.norm(dim=-1) / target.norm(dim=-1).clamp_min(1e-12)
    return {
        "relative_l2": float(diff.square().sum().div(target.square().sum()).sqrt()),
        "mean_token_error": float(tok.mean()),
        "p95_token_error": float(torch.quantile(tok, .95)),
        "cosine": float(F.cosine_similarity(pred, target, dim=-1).mean()),
    }


@torch.no_grad()
def evaluate(gate, up, x, gt_w, ut_w, dt_w, batch):
    hs, ht, fs, ft = [], [], [], []
    for xb in x.split(batch):
        gt, ut = xb @ gt_w.t(), xb @ ut_w.t()
        gs, us = gate(xb), up(xb)
        h1, h0 = F.silu(gs) * us, F.silu(gt) * ut
        hs.append(h1); ht.append(h0); fs.append(h1 @ dt_w.t()); ft.append(h0 @ dt_w.t())
    return {"hidden": metrics(torch.cat(hs), torch.cat(ht)),
            "final_mlp": metrics(torch.cat(fs), torch.cat(ft))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gate", required=True)
    p.add_argument("--up", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if not args.execute:
        raise SystemExit("Pass --execute.")
    device = torch.device("cuda:0")
    data = ROOT / args.data_root
    gate, up = load_latent(ROOT / args.gate, device), load_latent(ROOT / args.up, device)
    gt, ut, dt = teacher(42, "gate", device), teacher(42, "up", device), teacher(42, "down", device)
    rows = {}
    for split in ("validation", "test"):
        x = torch.load(data / f"{split}.pt", map_location=device, weights_only=True).float()
        rows[split] = evaluate(gate, up, x, gt, ut, dt, args.batch_size)
    Path(ROOT / args.output).write_text(json.dumps({
        "schema": "m22i_unbinarized_latent_control_v1",
        "layer": 42, "gate": args.gate, "up": args.up, "rows": rows,
    }, indent=2))
    print(ROOT / args.output)


if __name__ == "__main__":
    main()
