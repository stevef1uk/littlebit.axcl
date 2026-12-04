"""M55D-2: Stage 0 integrity checks and nonlinear functional distillation on Layer 27."""
import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from m55_common import (
    GROUP, check_resources, dense_mlp, metrics, q4_dequant, telemetry,
)
from m55_0_feasibility import int4_storage_bytes

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

ROOT = Path("checkpoints/Qwen2.5-Coder-14B-Instruct")
DATA = Path("training/activations/layer_27/m55d_coding_v1")


def load_teacher_weights(layer, device):
    idx = json.loads((ROOT / "model.safetensors.index.json").read_text())["weight_map"]
    ws = []
    for branch in ("gate", "up", "down"):
        key = f"model.layers.{layer}.mlp.{branch}_proj.weight"
        with safe_open(ROOT / idx[key], framework="pt", device="cpu") as f:
            ws.append(f.get_tensor(key).to(device=device, dtype=torch.float32))
    return ws


def norm_stats(tensor):
    norms = tensor.norm(dim=1)
    qs = torch.quantile(norms, torch.tensor([0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99], device=norms.device))
    return {
        "mean": float(norms.mean()),
        "std": float(norms.std()),
        "min": float(norms.min()),
        "max": float(norms.max()),
        "p01": float(qs[0]),
        "p05": float(qs[1]),
        "p25": float(qs[2]),
        "p50": float(qs[3]),
        "p75": float(qs[4]),
        "p95": float(qs[5]),
        "p99": float(qs[6]),
    }


def duplicate_count(tensor):
    seen = set()
    dups = 0
    arr = tensor.cpu().numpy()
    for i in range(len(arr)):
        h = hashlib.blake2b(arr[i].tobytes(), digest_size=16).digest()
        if h in seen:
            dups += 1
        else:
            seen.add(h)
    return dups


def stage0_checks(ws, train_x, train_y, val_x, val_y):
    assert train_x.shape == (65536, 5120) and train_y.shape == (65536, 5120)
    assert val_x.shape == (8192, 5120) and val_y.shape == (8192, 5120)
    assert train_x.dtype == train_y.dtype == val_x.dtype == val_y.dtype == torch.float32
    for t in (train_x, train_y, val_x, val_y):
        assert torch.isfinite(t).all()

    train_manifest = json.loads((DATA / "train_manifest.json").read_text())
    val_manifest = json.loads((DATA / "validation_manifest.json").read_text())
    assert sum(r["token_count"] for r in train_manifest) == len(train_x)
    assert sum(r["token_count"] for r in val_manifest) == len(val_x)

    idx = torch.linspace(0, len(train_x) - 1, 128, dtype=torch.long)
    recomputed = dense_mlp(train_x[idx].cuda(), ws).cpu()
    saved = train_y[idx]
    diff = recomputed - saved
    rel_l2 = float(diff.norm() / saved.norm().clamp_min(1e-12))
    assert rel_l2 < 1e-5, f"Stage 0 teacher recomputation failed: rel_l2={rel_l2}"

    return {
        "shapes_and_dtypes_ok": True,
        "all_finite": True,
        "manifest_aligned": True,
        "recompute_128_relative_l2": rel_l2,
        "recompute_128_max_abs": float(diff.abs().max()),
        "train_x_norms": norm_stats(train_x),
        "train_y_norms": norm_stats(train_y),
        "val_x_norms": norm_stats(val_x),
        "val_y_norms": norm_stats(val_y),
        "train_x_exact_duplicates": duplicate_count(train_x),
        "val_x_exact_duplicates": duplicate_count(val_x),
    }


class SlimSwiGLUMLP(nn.Module):
    """Compact dense SwiGLU MLP with reduced intermediate width n_mid'."""
    def __init__(self, n_mid, device="cuda"):
        super().__init__()
        self.n_mid = n_mid
        self.gate = nn.Parameter(torch.empty(n_mid, 5120, device=device))
        self.up = nn.Parameter(torch.empty(n_mid, 5120, device=device))
        self.down = nn.Parameter(torch.empty(5120, n_mid, device=device))

    @torch.no_grad()
    def init_from_teacher(self, ws, x_sample):
        # Activation-weighted energy selection from train sample only
        h = torch.cat([F.silu(F.linear(t, ws[0])) * F.linear(t, ws[1]) for t in x_sample.split(128)])
        score = h.square().mean(0) * ws[2].square().sum(0)
        ids = score.argsort(descending=True, stable=True)[:self.n_mid].sort().values
        self.gate.copy_(ws[0][ids])
        self.up.copy_(ws[1][ids])
        self.down.copy_(ws[2][:, ids])

    def forward(self, x):
        return F.linear(F.silu(F.linear(x, self.gate)) * F.linear(x, self.up), self.down)

    @torch.no_grad()
    def eval_int4(self, x):
        gq, uq, dq = q4_dequant(self.gate, GROUP), q4_dequant(self.up, GROUP), q4_dequant(self.down, GROUP)
        return torch.cat([F.linear(F.silu(F.linear(t, gq)) * F.linear(t, uq), dq) for t in x.split(256)])

    def storage_bytes(self):
        return 2 * int4_storage_bytes(self.n_mid, 5120) + int4_storage_bytes(5120, self.n_mid)

    def macs(self):
        return 3 * 5120 * self.n_mid


class SharedEncSwiGLUMLP(nn.Module):
    """Shared encoder B (r x 5120) -> gate/up (n_mid' x r) -> down (5120 x n_mid')."""
    def __init__(self, rank, n_mid, device="cuda"):
        super().__init__()
        self.rank = rank
        self.n_mid = n_mid
        self.B = nn.Parameter(torch.empty(rank, 5120, device=device))
        self.G = nn.Parameter(torch.empty(n_mid, rank, device=device))
        self.U = nn.Parameter(torch.empty(n_mid, rank, device=device))
        self.D = nn.Parameter(torch.empty(5120, n_mid, device=device))

    @torch.no_grad()
    def init_from_teacher(self, ws, x_sample):
        h = torch.cat([F.silu(F.linear(t, ws[0])) * F.linear(t, ws[1]) for t in x_sample.split(128)])
        score = h.square().mean(0) * ws[2].square().sum(0)
        ids = score.argsort(descending=True, stable=True)[:self.n_mid].sort().values
        wg, wu, wd = ws[0][ids], ws[1][ids], ws[2][:, ids]
        s = x_sample.square().mean(0).sqrt().clamp_min(1e-4)
        stacked = torch.cat([wg * s, wu * s], dim=0)
        _, _, vh = torch.linalg.svd(stacked, full_matrices=False)
        basis = vh[:self.rank]
        self.B.copy_(basis / s)
        self.G.copy_((wg * s) @ basis.T)
        self.U.copy_((wu * s) @ basis.T)
        self.D.copy_(wd)

    def forward(self, x):
        z = F.linear(x, self.B)
        return F.linear(F.silu(F.linear(z, self.G)) * F.linear(z, self.U), self.D)

    @torch.no_grad()
    def eval_int4(self, x):
        bq, gq, uq, dq = (q4_dequant(p, GROUP) for p in (self.B, self.G, self.U, self.D))
        outs = []
        for t in x.split(256):
            z = F.linear(t, bq)
            outs.append(F.linear(F.silu(F.linear(z, gq)) * F.linear(z, uq), dq))
        return torch.cat(outs)

    def storage_bytes(self):
        return (
            int4_storage_bytes(self.rank, 5120)
            + 2 * int4_storage_bytes(self.n_mid, self.rank)
            + int4_storage_bytes(5120, self.n_mid)
        )

    def macs(self):
        return self.rank * 5120 + 2 * self.n_mid * self.rank + 5120 * self.n_mid


class FactorizedLowRankMLP(nn.Module):
    """Three rank-r factorized projections (gate, up, down)."""
    def __init__(self, rank, device="cuda"):
        super().__init__()
        self.rank = rank
        self.gu = nn.Parameter(torch.empty(13824, rank, device=device))
        self.gv = nn.Parameter(torch.empty(rank, 5120, device=device))
        self.uu = nn.Parameter(torch.empty(13824, rank, device=device))
        self.uv = nn.Parameter(torch.empty(rank, 5120, device=device))
        self.du = nn.Parameter(torch.empty(5120, rank, device=device))
        self.dv = nn.Parameter(torch.empty(rank, 13824, device=device))

    @torch.no_grad()
    def init_from_teacher(self, ws, x_sample):
        h = torch.cat([F.silu(F.linear(t, ws[0])) * F.linear(t, ws[1]) for t in x_sample.split(128)])
        for w, act, u_p, v_p in (
            (ws[0], x_sample, self.gu, self.gv),
            (ws[1], x_sample, self.uu, self.uv),
            (ws[2], h, self.du, self.dv),
        ):
            s = act.square().mean(0).sqrt().clamp_min(1e-4)
            u, sig, vh = torch.linalg.svd(w * s, full_matrices=False)
            rt = sig[:self.rank].sqrt()
            u_p.copy_(u[:, :self.rank] * rt)
            v_p.copy_((rt[:, None] * vh[:self.rank, :]) / s)

    def forward(self, x):
        g = F.linear(F.linear(x, self.gv), self.gu)
        u = F.linear(F.linear(x, self.uv), self.uu)
        return F.linear(F.linear(F.silu(g) * u, self.dv), self.du)

    @torch.no_grad()
    def eval_int4(self, x):
        p = [q4_dequant(t, GROUP) for t in (self.gu, self.gv, self.uu, self.uv, self.du, self.dv)]
        outs = []
        for t in x.split(256):
            g = F.linear(F.linear(t, p[1]), p[0])
            u = F.linear(F.linear(t, p[3]), p[2])
            outs.append(F.linear(F.linear(F.silu(g) * u, p[5]), p[4]))
        return torch.cat(outs)

    def storage_bytes(self):
        return 2 * (int4_storage_bytes(13824, self.rank) + int4_storage_bytes(self.rank, 5120)) + (
            int4_storage_bytes(5120, self.rank) + int4_storage_bytes(self.rank, 13824)
        )

    def macs(self):
        return 3 * self.rank * (5120 + 13824)


def train_candidate(name, model, train_x, train_y, val_x, val_y, steps=600, batch=256, lr=1e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    with torch.no_grad():
        init_fp32 = metrics(torch.cat([model(t.cuda()) for t in val_x.split(256)]), val_y.cuda())
        init_int4 = metrics(model.eval_int4(val_x.cuda()), val_y.cuda())
        best_score = 0.5 * init_int4["relative_l2"] + 0.5 * init_int4["mean_token_relative_l2"]
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    rng = torch.Generator().manual_seed(55)
    history = []
    for step in range(steps):
        idx = torch.randperm(len(train_x), generator=rng)[:batch]
        xb = train_x[idx].cuda()
        yb = train_y[idx].cuda()
        opt.zero_grad(set_to_none=True)
        pred = model(xb)
        loss = (pred - yb).square().sum() / yb.square().sum().clamp_min(1e-12)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if (step + 1) % 100 == 0 or step + 1 == steps:
            with torch.no_grad():
                mv_int4 = metrics(model.eval_int4(val_x.cuda()), val_y.cuda())
                score = 0.5 * mv_int4["relative_l2"] + 0.5 * mv_int4["mean_token_relative_l2"]
                history.append({"step": step + 1, "val_int4_rel_l2": mv_int4["relative_l2"], "val_int4_tok_l2": mv_int4["mean_token_relative_l2"]})
                if score < best_score:
                    best_score = score
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    with torch.no_grad():
        final_fp32 = metrics(torch.cat([model(t.cuda()) for t in val_x.split(256)]), val_y.cuda())
        final_int4 = metrics(model.eval_int4(val_x.cuda()), val_y.cuda())
    return {
        "name": name,
        "storage_bytes": model.storage_bytes(),
        "storage_mib": model.storage_bytes() / 2**20,
        "macs_per_token": model.macs(),
        "init_fp32": init_fp32,
        "init_int4": init_int4,
        "final_fp32": final_fp32,
        "final_int4": final_int4,
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=27)
    parser.add_argument("--output", type=Path, default=Path("experiments/m55/m55d_2_val_results.json"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    res_init = check_resources()
    t0 = time.monotonic()
    ws = load_teacher_weights(args.layer, "cuda")

    # Never load evaluation.pt or evaluation_teacher_y.pt in M55D-2!
    train_x = torch.load(DATA / "train.pt", map_location="cpu", weights_only=True)
    train_y = torch.load(DATA / "train_teacher_y.pt", map_location="cpu", weights_only=True)
    val_x = torch.load(DATA / "validation.pt", map_location="cpu", weights_only=True)
    val_y = torch.load(DATA / "validation_teacher_y.pt", map_location="cpu", weights_only=True)

    s0 = stage0_checks(ws, train_x, train_y, val_x, val_y)
    print("STAGE 0 PASS:", json.dumps({k: v for k, v in s0.items() if "norms" not in k}), flush=True)

    with torch.no_grad():
        dense_int4_ws = [q4_dequant(w, GROUP) for w in ws]
        val_dense_int4 = metrics(
            torch.cat([dense_mlp(t.cuda(), dense_int4_ws) for t in val_x.split(256)]),
            val_y.cuda(),
        )
        del dense_int4_ws
    print("Matched val dense_int4_g128:", val_dense_int4, flush=True)

    candidates = [
        ("slim_swiglu_5120", SlimSwiGLUMLP(5120, "cuda")),
        ("slim_swiglu_6144", SlimSwiGLUMLP(6144, "cuda")),
        ("shared_enc_r1024_m8192", SharedEncSwiGLUMLP(1024, 8192, "cuda")),
        ("factorized_lr_r1536", FactorizedLowRankMLP(1536, "cuda")),
    ]
    sample_x = train_x[:2048].cuda()
    results = []
    for name, model in candidates:
        model.init_from_teacher(ws, sample_x)
        res = train_candidate(name, model, train_x, train_y, val_x, val_y, steps=600, batch=256, lr=1e-3)
        results.append(res)
        print(
            f"{name:24s} | {res['storage_mib']:5.2f} MiB | init_int4={res['init_int4']['relative_l2']:.4f} -> "
            f"final_fp32={res['final_fp32']['relative_l2']:.4f} | final_int4={res['final_int4']['relative_l2']:.4f} | "
            f"tok={res['final_int4']['mean_token_relative_l2']:.4f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    out = {
        "experiment": "M55D-2",
        "layer": args.layer,
        "stage0": s0,
        "val_dense_int4_g128": val_dense_int4,
        "candidates": results,
        "runtime_seconds": time.monotonic() - t0,
        "resources_init": res_init,
        "telemetry": telemetry("cuda"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False))
    print(f"Saved {args.output} in {out['runtime_seconds']:.1f}s")


if __name__ == "__main__":
    main()
