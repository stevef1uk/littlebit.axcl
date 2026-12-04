"""M55-R1: Budget-matched S + UV^T residual structured operators on Layer 27."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from m55_common import (
    GROUP, check_resources, dense_baselines, dense_mlp, dequantize_int4,
    load_splits, load_weights, metrics, q4_dequant, quantize_int4_row, telemetry,
)
from m55_0_feasibility import N_IN, N_MID
from m55_r1_design import build_design, block_diag_spec


def quantize_tensor(w):
    if w.shape[1] % GROUP == 0:
        return q4_dequant(w, GROUP)
    return dequantize_int4(*quantize_int4_row(w))


def act_weighted_svd(w, x_act, rank):
    """Fit W ~ U @ V minimizing ||(W - UV) X^T||_F using fit-only activations."""
    s = x_act.square().mean(0).sqrt()
    s = s.clamp_min(s.mean().clamp_min(1e-8) * 1e-4)
    ws = w * s.unsqueeze(0)
    u, sig, vh = torch.linalg.svd(ws, full_matrices=False)
    k = min(rank, len(sig))
    rt = sig[:k].sqrt()
    U = (u[:, :k] * rt).contiguous()
    V = ((rt[:, None] * vh[:k, :]) / s.unsqueeze(0)).contiguous()
    return U, V


def extract_blocks(w, k_blocks, in_b, out_b, perm_in=None, perm_out=None):
    """Extract K diagonal blocks from w (optionally permuted) and return (blocks, dense_s)."""
    wp = w
    if perm_out is not None:
        wp = wp[perm_out]
    if perm_in is not None:
        wp = wp[:, perm_in]
    m_pad = k_blocks * out_b
    n_pad = k_blocks * in_b
    if wp.shape[0] < m_pad or wp.shape[1] < n_pad:
        wp_pad = F.pad(wp, (0, n_pad - wp.shape[1], 0, m_pad - wp.shape[0]))
    else:
        wp_pad = wp
    blocks = torch.empty(k_blocks, out_b, in_b, device=w.device, dtype=w.dtype)
    s_pad = torch.zeros_like(wp_pad)
    for k in range(k_blocks):
        blk = wp_pad[k * out_b:(k + 1) * out_b, k * in_b:(k + 1) * in_b]
        blocks[k].copy_(blk)
        s_pad[k * out_b:(k + 1) * out_b, k * in_b:(k + 1) * in_b] = blk
    s_dense = s_pad[:w.shape[0], :w.shape[1]]
    if perm_out is not None or perm_in is not None:
        s_unperm = torch.empty_like(s_dense)
        if perm_out is not None and perm_in is not None:
            inv_out = torch.argsort(perm_out)
            inv_in = torch.argsort(perm_in)
            s_unperm = s_dense[inv_out][:, inv_in]
        else:
            s_unperm = s_dense
        s_dense = s_unperm
    return blocks, s_dense


def block_forward(x, blocks, n_in_orig, n_out_orig, perm_in=None, inv_out=None):
    if perm_in is not None:
        x = x[:, perm_in]
    k, out_b, in_b = blocks.shape
    n_in_pad = k * in_b
    if x.shape[1] < n_in_pad:
        x = F.pad(x, (0, n_in_pad - x.shape[1]))
    xb = x.reshape(x.shape[0], k, in_b).transpose(0, 1)
    yb = torch.bmm(xb, blocks.transpose(1, 2)).transpose(0, 1).reshape(x.shape[0], k * out_b)
    yb = yb[:, :n_out_orig]
    if inv_out is not None:
        yb = yb[:, inv_out]
    return yb


class ResidualStructProj(nn.Module):
    def __init__(self, in_dim, out_dim, k_blocks, rank, permuted=False, reverse=False, device="cpu"):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.k_blocks = k_blocks
        self.rank = rank
        self.permuted = permuted
        self.reverse = reverse

        if k_blocks > 0:
            spec = block_diag_spec(k_blocks)
            self.in_b = spec["in_b"] if in_dim == N_IN else spec["out_b"]
            self.out_b = spec["out_b"] if in_dim == N_IN else spec["in_b"]
            self.blocks = nn.Parameter(torch.zeros(k_blocks, self.out_b, self.in_b, device=device))
        else:
            self.in_b = 0
            self.out_b = 0
            self.blocks = None

        self.U = nn.Parameter(torch.zeros(out_dim, rank, device=device))
        self.V = nn.Parameter(torch.zeros(rank, in_dim, device=device))
        self.register_buffer("perm_in", None)
        self.register_buffer("perm_out", None)
        self.register_buffer("inv_out", None)

    @torch.no_grad()
    def init_from_weight(self, w, x_act, perm_in=None, perm_out=None):
        if self.permuted and perm_in is not None and perm_out is not None:
            self.perm_in = perm_in
            self.perm_out = perm_out
            self.inv_out = torch.argsort(perm_out)

        if self.k_blocks == 0:
            u, v = act_weighted_svd(w, x_act, self.rank)
            self.U.copy_(u)
            self.V.copy_(v)
            return

        if not self.reverse:
            blks, s_dense = extract_blocks(w, self.k_blocks, self.in_b, self.out_b, self.perm_in, self.perm_out)
            self.blocks.copy_(blks)
            residual = w - s_dense
            u, v = act_weighted_svd(residual, x_act, self.rank)
            self.U.copy_(u)
            self.V.copy_(v)
        else:
            u, v = act_weighted_svd(w, x_act, self.rank)
            self.U.copy_(u)
            self.V.copy_(v)
            residual = w - u @ v
            blks, _ = extract_blocks(residual, self.k_blocks, self.in_b, self.out_b, self.perm_in, self.perm_out)
            self.blocks.copy_(blks)

    def forward_with(self, x, blocks, U, V):
        y_lr = F.linear(F.linear(x, V), U)
        if blocks is None:
            return y_lr
        y_s = block_forward(x, blocks, self.in_dim, self.out_dim, self.perm_in, self.inv_out)
        return y_s + y_lr

    def forward(self, x):
        return self.forward_with(x, self.blocks, self.U, self.V)

    @torch.no_grad()
    def quantized_parts(self):
        uq = quantize_tensor(self.U)
        vq = quantize_tensor(self.V)
        if self.blocks is None:
            return None, uq, vq
        bq = quantize_tensor(self.blocks.reshape(-1, self.in_b)).reshape_as(self.blocks)
        return bq, uq, vq


class ResidualStructMLP(nn.Module):
    def __init__(self, k_blocks, rank, permuted=False, reverse=False, device="cpu"):
        super().__init__()
        self.gate = ResidualStructProj(N_IN, N_MID, k_blocks, rank, permuted, reverse, device)
        self.up = ResidualStructProj(N_IN, N_MID, k_blocks, rank, permuted, reverse, device)
        self.down = ResidualStructProj(N_MID, N_IN, k_blocks, rank, permuted, reverse, device)

    @torch.no_grad()
    def init_from_weights(self, ws, fit_x):
        h_fit = torch.cat([F.silu(F.linear(t, ws[0])) * F.linear(t, ws[1]) for t in fit_x.split(128)])
        # Activation-informed permutations using fit-set statistics only
        in_perm = torch.argsort(fit_x.square().mean(0), descending=True, stable=True)
        mid_score = h_fit.square().mean(0).sqrt() * ws[2].norm(dim=0)
        mid_perm = torch.argsort(mid_score, descending=True, stable=True)
        out_perm = torch.argsort(ws[2].norm(dim=1), descending=True, stable=True)
        self.gate.init_from_weight(ws[0], fit_x, in_perm, mid_perm)
        self.up.init_from_weight(ws[1], fit_x, in_perm, mid_perm)
        self.down.init_from_weight(ws[2], h_fit, mid_perm, out_perm)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

    @torch.no_grad()
    def eval_int4(self, x):
        g_p = self.gate.quantized_parts()
        u_p = self.up.quantized_parts()
        d_p = self.down.quantized_parts()
        outs = []
        for t in x.split(128):
            g = self.gate.forward_with(t, *g_p)
            u = self.up.forward_with(t, *u_p)
            outs.append(self.down.forward_with(F.silu(g) * u, *d_p))
        return torch.cat(outs)


def fit_quant_aware(model, fit_x, fit_y, val_x, val_y, steps=90, lr=1e-3, max_rel_delta=0.25):
    """Bounded alternating/joint optimization with quantized validation checkpoint selection."""
    init_norms = {n: p.detach().norm().clamp_min(1e-8) for n, p in model.named_parameters()}
    init_copy = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    with torch.no_grad():
        m0 = metrics(model.eval_int4(val_x), val_y)
        best_score = 0.5 * m0["relative_l2"] + 0.5 * m0["mean_token_relative_l2"]
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    rng = torch.Generator(device=fit_x.device).manual_seed(55)
    patience = 0
    for step in range(steps):
        idx = torch.randperm(len(fit_x), device=fit_x.device, generator=rng)[:128]
        opt.zero_grad(set_to_none=True)
        pred = model(fit_x[idx])
        loss = (pred - fit_y[idx]).square().sum() / fit_y[idx].square().sum().clamp_min(1e-12)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for n, p in model.named_parameters():
                delta = p - init_copy[n]
                cap = max_rel_delta * init_norms[n]
                dn = delta.norm()
                if dn > cap:
                    p.copy_(init_copy[n] + delta * (cap / dn))
        if (step + 1) % 15 == 0 or step + 1 == steps:
            with torch.no_grad():
                mv = metrics(model.eval_int4(val_x), val_y)
                score = 0.5 * mv["relative_l2"] + 0.5 * mv["mean_token_relative_l2"]
            if score < best_score:
                best_score = score
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= 2:
                    break
    model.load_state_dict(best_state)
    return best_score


def self_test():
    torch.manual_seed(55)
    w = torch.randn(256, 128)
    x = torch.randn(8, 128)
    pin = torch.randperm(128)
    pout = torch.randperm(256)
    blks, s_dense = extract_blocks(w, 4, 32, 64, pin, pout)
    y_exp = x @ s_dense.T
    y_blk = block_forward(x, blks, 128, 256, pin, torch.argsort(pout))
    assert torch.allclose(y_exp, y_blk, atol=1e-4, rtol=1e-4)
    u, v = act_weighted_svd(w, x, 128)
    assert torch.allclose(u @ v, w, atol=1e-3, rtol=1e-3)
    print("M55-R1 SELF TEST PASS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=27)
    parser.add_argument("--output", type=Path, default=Path("experiments/m55/m55_r1_layer27.json"))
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

    design = build_design()["configs"]
    screen_results = []
    for cfg in design:
        if not cfg["eligible"]:
            continue
        model = ResidualStructMLP(
            cfg["k_blocks"], cfg["rank"], cfg["permuted"], cfg["reverse_order"], device
        )
        model.init_from_weights(ws, fit)
        with torch.no_grad():
            m_fp32 = metrics(torch.cat([model(t) for t in ev.split(128)]), teacher_eval)
            m_int4 = metrics(model.eval_int4(ev), teacher_eval)
            mv_int4 = metrics(model.eval_int4(val), teacher_val)
        row = {
            **cfg,
            "init_fp32": m_fp32,
            "init_int4": m_int4,
            "init_val_score": 0.5 * mv_int4["relative_l2"] + 0.5 * mv_int4["mean_token_relative_l2"],
            "passes_gate3": m_int4["relative_l2"] <= gate_rel and m_int4["mean_token_relative_l2"] <= gate_tok,
        }
        screen_results.append(row)
        print(
            f"{cfg['name']:36s} | {cfg['storage_mib']:5.2f} MiB | fp32={m_fp32['relative_l2']:.4f} | "
            f"int4={m_int4['relative_l2']:.4f} | tok={m_int4['mean_token_relative_l2']:.4f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    # Optimize top 3 promising candidates by quantized validation score + 46.9 MiB low-rank control
    top_names = [
        r["name"] for r in sorted(screen_results, key=lambda x: x["init_val_score"])[:3]
    ]
    if "A_lr_b46.9_r1664" not in top_names:
        top_names.append("A_lr_b46.9_r1664")

    optimized_results = []
    for name in top_names:
        cfg = next(r for r in screen_results if r["name"] == name)
        model = ResidualStructMLP(
            cfg["k_blocks"], cfg["rank"], cfg["permuted"], cfg["reverse_order"], device
        )
        model.init_from_weights(ws, fit)
        best_val = fit_quant_aware(model, fit, teacher_fit, val, teacher_val, steps=90, lr=1e-3)
        with torch.no_grad():
            opt_fp32 = metrics(torch.cat([model(t) for t in ev.split(128)]), teacher_eval)
            opt_int4 = metrics(model.eval_int4(ev), teacher_eval)
        passes = opt_int4["relative_l2"] <= gate_rel and opt_int4["mean_token_relative_l2"] <= gate_tok
        opt_row = {
            "name": name,
            "budget_mib": cfg["budget_mib"],
            "storage_mib": cfg["storage_mib"],
            "init_int4": cfg["init_int4"],
            "best_quant_val_score": best_val,
            "opt_fp32": opt_fp32,
            "opt_int4": opt_int4,
            "passes_gate3": passes,
        }
        optimized_results.append(opt_row)
        print(
            f"OPT {name:32s} | init={cfg['init_int4']['relative_l2']:.4f} -> "
            f"opt_fp32={opt_fp32['relative_l2']:.4f} | opt_int4={opt_int4['relative_l2']:.4f} | "
            f"tok={opt_int4['mean_token_relative_l2']:.4f} | pass={passes}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    out = {
        "experiment": "M55-R1",
        "layer": args.layer,
        "dataset": split_meta,
        "baselines": baselines,
        "gate3_thresholds": {"relative_l2": gate_rel, "mean_token_relative_l2": gate_tok},
        "init_screen": screen_results,
        "optimized": optimized_results,
        "runtime_seconds": time.monotonic() - start,
        "resources_init": res_init,
        "telemetry": telemetry(device),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False))
    print(f"Saved {args.output} in {out['runtime_seconds']:.1f}s")


if __name__ == "__main__":
    main()
