"""M55B: Block-diagonal transformations with permutation and learned mixing."""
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
from m55_0_feasibility import block_diagonal_candidates, int4_storage_bytes


def monarch_perm(n, b):
    """Transpose permutation (n//b, b) -> (b, n//b) flattened."""
    k = n // b
    return torch.arange(n).reshape(k, b).T.reshape(-1).contiguous()


def block_bmm(x, blocks):
    """Execute batched block-diagonal linear: x [B, K*in_b], blocks [K, out_b, in_b]."""
    k, out_b, in_b = blocks.shape
    xb = x.reshape(x.shape[0], k, in_b).transpose(0, 1)  # [K, B, in_b]
    yb = torch.bmm(xb, blocks.transpose(1, 2))  # [K, B, out_b]
    return yb.transpose(0, 1).reshape(x.shape[0], k * out_b)


class BlockDiagProj(nn.Module):
    def __init__(self, in_dim, out_dim, b, stages, perm_mode="monarch", learned_mix=False, device="cpu"):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.b = b
        self.stages = stages
        self.learned_mix = learned_mix

        small = min(in_dim, out_dim)
        large = max(in_dim, out_dim)
        k_in = small // b
        out_per_block = math.ceil((large / k_in) / b) * b
        self.n_pad = k_in * out_per_block
        self.k_mid = self.n_pad // b

        if perm_mode == "monarch":
            perm = monarch_perm(self.n_pad, b)
        elif perm_mode == "stride_act":
            # Interleave blocks with prime stride to spread high-energy channels
            perm = (torch.arange(self.n_pad) * (self.k_mid + 1)) % self.n_pad
        else:
            raise ValueError(perm_mode)
        self.register_buffer("perm", perm.to(device))

        blocks = []
        if in_dim < out_dim:
            blocks.append(nn.Parameter(torch.empty(k_in, out_per_block, b, device=device)))
            for _ in range(stages - 1):
                blocks.append(nn.Parameter(torch.empty(self.k_mid, b, b, device=device)))
        else:
            for _ in range(stages - 1):
                blocks.append(nn.Parameter(torch.empty(self.k_mid, b, b, device=device)))
            blocks.append(nn.Parameter(torch.empty(k_in, b, out_per_block, device=device)))
        self.blocks = nn.ParameterList(blocks)
        if learned_mix:
            self.mix_scale = nn.Parameter(torch.ones(stages - 1, self.n_pad, device=device))

    @torch.no_grad()
    def init_from_weight(self, w):
        """Initialize first/last blocks from corresponding dense sub-blocks; middle as identity."""
        for i, p in enumerate(self.blocks):
            if p.shape[1] == p.shape[2]:
                p.zero_()
                eye = torch.eye(p.shape[1], device=p.device)
                p.copy_(eye.unsqueeze(0).expand_as(p))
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
                h = h[:, self.perm]
                if self.learned_mix:
                    h = h * self.mix_scale[i]
        return h[:, :self.out_dim] if self.in_dim < self.out_dim else h

    def forward(self, x):
        return self.forward_with_blocks(x, self.blocks)

    def quantized_blocks(self):
        return [
            q4_dequant(blk.reshape(-1, blk.shape[2])).reshape_as(blk)
            for blk in self.blocks
        ]

    def storage_bytes(self):
        total = sum(
            blk.shape[0] * int4_storage_bytes(blk.shape[1], blk.shape[2])
            for blk in self.blocks
        )
        if self.learned_mix:
            total += self.mix_scale.numel() * 2
        return total

    def macs(self):
        m = sum(blk.numel() for blk in self.blocks)
        if self.learned_mix:
            m += self.mix_scale.numel()
        return m


class BlockDiagMLP(nn.Module):
    def __init__(self, b, stages, perm_mode="monarch", learned_mix=False, device="cpu"):
        super().__init__()
        self.gate = BlockDiagProj(5120, 13824, b, stages, perm_mode, learned_mix, device)
        self.up = BlockDiagProj(5120, 13824, b, stages, perm_mode, learned_mix, device)
        self.down = BlockDiagProj(13824, 5120, b, stages, perm_mode, learned_mix, device)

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


def fit_model(model, fit_x, fit_y, val_x, val_y, steps=120, lr=3e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    best_val = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    rng = torch.Generator(device=fit_x.device).manual_seed(55)
    for step in range(steps):
        idx = torch.randperm(len(fit_x), device=fit_x.device, generator=rng)[:128]
        opt.zero_grad(set_to_none=True)
        pred = model(fit_x[idx])
        loss = (pred - fit_y[idx]).square().sum() / fit_y[idx].square().sum().clamp_min(1e-12)
        loss.backward()
        opt.step()
        if (step + 1) % 30 == 0 or step + 1 == steps:
            with torch.no_grad():
                val_pred = torch.cat([model(t) for t in val_x.split(128)])
                val_rel = float((val_pred - val_y).norm() / val_y.norm())
            if val_rel < best_val:
                best_val = val_rel
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best_val


def self_test():
    torch.manual_seed(55)
    blocks = torch.randn(4, 16, 8)
    x = torch.randn(3, 32)
    explicit = torch.block_diag(*[blocks[i] for i in range(4)])
    assert torch.allclose(block_bmm(x, blocks), x @ explicit.T, atol=1e-5, rtol=1e-5)
    proj = BlockDiagProj(256, 384, 128, 2)
    w = torch.randn(384, 256)
    proj.init_from_weight(w)
    assert proj.macs() == sum(b.numel() for b in proj.blocks)
    assert len(proj.quantized_blocks()) == 2
    assert torch.isfinite(proj(torch.randn(4, 256))).all()
    print("M55B SELF TEST PASS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=27)
    parser.add_argument("--output", type=Path, default=Path("experiments/m55/m55b_layer27.json"))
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

    feasible = {c["name"]: c for c in block_diagonal_candidates() if c["screen_eligible"]}
    results = []
    configs = [
        (b, s, perm, mix)
        for b, s in ((128, 2), (128, 3), (256, 2), (256, 3), (512, 2), (512, 3), (1024, 2))
        for perm, mix in (("monarch", False), ("stride_act", True))
    ]
    for b, stages, perm, mix in configs:
        name = f"blockdiag_b{b}_s{stages}"
        assert name in feasible
        model = BlockDiagMLP(b, stages, perm, mix, device)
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
            "name": f"{name}_{perm}{'_mix' if mix else ''}",
            "block_width": b,
            "stages": stages,
            "perm": perm,
            "learned_mix": mix,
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
        print(f"{row['name']:32s} | red={red*100:5.1f}% | init={init_int4['relative_l2']:.4f} | fit_fp32={fit_fp32['relative_l2']:.4f} | fit_int4={fit_int4['relative_l2']:.4f} | pass={passes}", flush=True)
        del model
        torch.cuda.empty_cache()

    out = {
        "experiment": "M55B",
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
