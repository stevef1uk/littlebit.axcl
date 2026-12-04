"""M55C: Block-butterfly structured transformations for Qwen2.5-Coder-14B MLP."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from m55_common import (
    GROUP, check_resources, dense_baselines, dense_mlp, load_splits,
    load_weights, metrics, q4_dequant, telemetry,
)
from m55_0_feasibility import butterfly_candidates, int4_storage_bytes
from m55b_blockdiag import block_bmm, fit_model


def butterfly_perm(n, b, stage, total_stages):
    """Hierarchical radix-stride block-butterfly permutation on n elements."""
    k = n // b
    if total_stages == 2:
        return torch.arange(n).reshape(k, b).T.reshape(-1).contiguous()
    # 3-stage radix-2/block stride permutation
    stride = 2 ** stage
    idx = torch.arange(k)
    perm_k = (idx // stride) * stride + ((idx + (stride // 2)) % stride)
    # Mix within and across paired blocks
    half = b // 2
    base = torch.arange(n).reshape(k, 2, half)
    paired = base[perm_k]
    return torch.cat([base[:, 0, :], paired[:, 1, :]], dim=1).reshape(-1).contiguous()


class BlockButterflyProj(nn.Module):
    def __init__(self, in_dim, out_dim, b, stages, device="cpu"):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.b = b
        self.stages = stages
        self.n_pad = 16384
        self.k_mid = self.n_pad // b
        self.k_in = min(in_dim, out_dim) // b
        self.b_out = math.ceil((self.n_pad / self.k_in) / b) * b
        self.n_pad = self.k_in * self.b_out
        self.k_mid = self.n_pad // b

        perms = [butterfly_perm(self.n_pad, b, s, stages) for s in range(stages - 1)]
        for i, p in enumerate(perms):
            self.register_buffer(f"perm_{i}", p.to(device))

        blocks = []
        if in_dim < out_dim:
            blocks.append(nn.Parameter(torch.empty(self.k_in, self.b_out, b, device=device)))
            for _ in range(stages - 1):
                blocks.append(nn.Parameter(torch.empty(self.k_mid, b, b, device=device)))
        else:
            for _ in range(stages - 1):
                blocks.append(nn.Parameter(torch.empty(self.k_mid, b, b, device=device)))
            blocks.append(nn.Parameter(torch.empty(self.k_in, b, self.b_out, device=device)))
        self.blocks = nn.ParameterList(blocks)

    @torch.no_grad()
    def init_from_weight(self, w):
        for p in self.blocks:
            if p.shape[1] == p.shape[2]:
                p.copy_(torch.eye(p.shape[1], device=p.device).unsqueeze(0).expand_as(p))
        if self.in_dim < self.out_dim:
            k_in, out_b, b = self.blocks[0].shape
            w_pad = F.pad(w, (0, 0, 0, self.n_pad - self.out_dim))
            for k in range(k_in):
                self.blocks[0][k].copy_(w_pad[k * out_b:(k + 1) * out_b, k * b:(k + 1) * b])
        else:
            k_in, b, out_b = self.blocks[-1].shape
            w_pad = F.pad(w, (0, self.n_pad - self.in_dim, 0, 0))
            for k in range(k_in):
                self.blocks[-1][k].copy_(w_pad[k * b:(k + 1) * b, k * out_b:(k + 1) * out_b])

    def forward_with_blocks(self, x, block_list):
        if self.in_dim > self.out_dim and x.shape[1] < self.n_pad:
            x = F.pad(x, (0, self.n_pad - x.shape[1]))
        h = x
        for i, blk in enumerate(block_list):
            h = block_bmm(h, blk)
            if i < len(block_list) - 1:
                h = h[:, getattr(self, f"perm_{i}")]
        return h[:, :self.out_dim] if self.in_dim < self.out_dim else h

    def forward(self, x):
        return self.forward_with_blocks(x, self.blocks)

    def quantized_blocks(self):
        return [q4_dequant(blk.reshape(-1, blk.shape[2])).reshape_as(blk) for blk in self.blocks]

    def storage_bytes(self):
        return sum(blk.shape[0] * int4_storage_bytes(blk.shape[1], blk.shape[2]) for blk in self.blocks)

    def macs(self):
        return sum(blk.numel() for blk in self.blocks)


class BlockButterflyMLP(nn.Module):
    def __init__(self, b, stages, device="cpu"):
        super().__init__()
        self.gate = BlockButterflyProj(5120, 13824, b, stages, device)
        self.up = BlockButterflyProj(5120, 13824, b, stages, device)
        self.down = BlockButterflyProj(13824, 5120, b, stages, device)

    def init_from_weights(self, ws):
        self.gate.init_from_weight(ws[0])
        self.up.init_from_weight(ws[1])
        self.down.init_from_weight(ws[2])

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

    @torch.no_grad()
    def eval_int4(self, x):
        qs = [p.quantized_blocks() for p in (self.gate, self.up, self.down)]
        outs = []
        for t in x.split(128):
            g = self.gate.forward_with_blocks(t, qs[0])
            u = self.up.forward_with_blocks(t, qs[1])
            outs.append(self.down.forward_with_blocks(F.silu(g) * u, qs[2]))
        return torch.cat(outs)

    def storage_bytes(self):
        return self.gate.storage_bytes() + self.up.storage_bytes() + self.down.storage_bytes()

    def macs(self):
        return self.gate.macs() + self.up.macs() + self.down.macs()


def self_test():
    torch.manual_seed(55)
    proj = BlockButterflyProj(256, 384, 128, 2)
    x = torch.randn(4, 256)
    y = proj(x)
    assert y.shape == (4, 384) and torch.isfinite(y).all()
    assert proj.macs() == sum(b.numel() for b in proj.blocks)
    assert len(proj.quantized_blocks()) == 2
    print("M55C SELF TEST PASS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=27)
    parser.add_argument("--output", type=Path, default=Path("experiments/m55/m55c_layer27.json"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    res_init = check_resources()
    start = time.monotonic()
    device = "cuda"
    fit, val, ev, split_meta = load_splits(args.layer, device)
    ws = load_weights(args.layer, device)
    with torch.no_grad():
        teacher_fit = dense_mlp(fit, ws)
        teacher_val = dense_mlp(val, ws)
        teacher_eval = dense_mlp(ev, ws)
        baselines = dense_baselines(ws, ev, teacher_eval)
    base_int4 = baselines["dense_int4_g128"]
    gate_rel = base_int4["relative_l2"] * 1.25
    gate_tok = base_int4["mean_token_relative_l2"] * 1.25
    dense_bytes = 3 * int4_storage_bytes(13824, 5120)

    feasible = {c["name"]: c for c in butterfly_candidates() if c["screen_eligible"]}
    results = []
    for b, stages in ((128, 2), (128, 3), (256, 2)):
        name = f"block_butterfly_b{b}_s{stages}"
        assert name in feasible
        model = BlockButterflyMLP(b, stages, device)
        model.init_from_weights(ws)
        with torch.no_grad():
            init_fp32 = metrics(torch.cat([model(t) for t in ev.split(128)]), teacher_eval)
            init_int4 = metrics(model.eval_int4(ev), teacher_eval)
        val_best = fit_model(model, fit, teacher_fit, val, teacher_val, steps=120, lr=3e-3)
        with torch.no_grad():
            fit_fp32 = metrics(torch.cat([model(t) for t in ev.split(128)]), teacher_eval)
            fit_int4 = metrics(model.eval_int4(ev), teacher_eval)
        s_bytes = model.storage_bytes()
        red = 1.0 - s_bytes / dense_bytes
        passes = fit_int4["relative_l2"] <= gate_rel and fit_int4["mean_token_relative_l2"] <= gate_tok and red >= 0.55
        row = {
            "name": name,
            "block_width": b,
            "stages": stages,
            "storage_bytes": s_bytes,
            "payload_reduction": red,
            "macs_per_token": model.macs(),
            "init_fp32": init_fp32,
            "init_int4": init_int4,
            "val_best_fp32_rel_l2": val_best,
            "fitted_fp32": fit_fp32,
            "fitted_int4": fit_int4,
            "passes_gate3": passes,
        }
        results.append(row)
        print(f"{name:24s} | red={red*100:5.1f}% | init={init_int4['relative_l2']:.4f} | fit_fp32={fit_fp32['relative_l2']:.4f} | fit_int4={fit_int4['relative_l2']:.4f} | pass={passes}", flush=True)
        del model
        torch.cuda.empty_cache()

    out = {
        "experiment": "M55C",
        "layer": args.layer,
        "dataset": split_meta,
        "baselines": baselines,
        "gate3_thresholds": {"relative_l2": gate_rel, "mean_token_relative_l2": gate_tok},
        "configs": results,
        "best_int4": min(results, key=lambda r: r["fitted_int4"]["relative_l2"]),
        "runtime_seconds": time.monotonic() - start,
        "resources_init": res_init,
        "telemetry": telemetry(device),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False))
    print(f"Saved {args.output} in {out['runtime_seconds']:.1f}s")


if __name__ == "__main__":
    main()
