"""M55D-3: Corrected functional distillation with balanced objective and LR calibration."""
import argparse
import hashlib
import json
import resource
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from m55_common import (
    GROUP, check_resources, dense_mlp, dequantize_int4, q4_dequant,
    quantize_int4_row, telemetry,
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


def eval_metrics(value, reference):
    delta = value - reference
    tok_err = delta.norm(dim=1) / reference.norm(dim=1).clamp_min(1e-12)
    qs = torch.quantile(tok_err, torch.tensor([0.50, 0.90, 0.95, 0.99], device=tok_err.device))
    return {
        "relative_l2": float(delta.norm() / reference.norm().clamp_min(1e-12)),
        "mean_token_relative_l2": float(tok_err.mean()),
        "token_p50_relative_l2": float(qs[0]),
        "token_p90_relative_l2": float(qs[1]),
        "token_p95_relative_l2": float(qs[2]),
        "token_p99_relative_l2": float(qs[3]),
        "mean_token_cosine": float(F.cosine_similarity(value, reference, dim=1).mean()),
        "aggregate_cosine": float(F.cosine_similarity(value.flatten(), reference.flatten(), dim=0)),
    }


def balanced_loss(pred, target, q_batch, Q_mean, eps):
    err_sq = (pred - target).square().sum(dim=1)
    l_global = err_sq.sum() / (pred.shape[0] * Q_mean)
    l_token = (err_sq / q_batch.clamp_min(eps)).mean()
    return 0.5 * l_global + 0.5 * l_token, l_global, l_token


def self_test():
    torch.manual_seed(55)
    pred = torch.randn(4, 8)
    tgt = torch.randn(4, 8)
    q = tgt.square().sum(dim=1)
    Q_mean = float(q.mean())
    eps = 1e-6
    tot, lg, lt = balanced_loss(pred, tgt, q, Q_mean, eps)
    # Independent scalar reference
    errs = [sum((pred[i, j] - tgt[i, j]) ** 2 for j in range(8)) for i in range(4)]
    ref_g = sum(errs) / (4 * Q_mean)
    ref_t = sum(errs[i] / max(float(q[i]), eps) for i in range(4)) / 4
    ref_tot = 0.5 * ref_g + 0.5 * ref_t
    assert abs(float(lg) - ref_g) < 1e-5
    assert abs(float(lt) - ref_t) < 1e-5
    assert abs(float(tot) - ref_tot) < 1e-5
    print("M55D-3 SELF TEST PASS")


def check_cross_split_duplicates(train_x, val_x):
    def row_hashes(t):
        arr = t.cpu().numpy()
        return [hashlib.blake2b(arr[i].tobytes(), digest_size=16).digest() for i in range(len(arr))]
    ht = row_hashes(train_x)
    hv = row_hashes(val_x)
    st, sv = set(ht), set(hv)
    return {
        "train_tokens": len(ht),
        "train_unique": len(st),
        "train_internal_duplicates": len(ht) - len(st),
        "val_tokens": len(hv),
        "val_unique": len(sv),
        "val_internal_duplicates": len(hv) - len(sv),
        "cross_split_exact_duplicates": sum(1 for h in hv if h in st),
    }


def ridge_compensate(h_train, y_train, prior_down, ratio):
    gram = h_train.T @ h_train
    scale = gram.diagonal().mean().clamp_min(1e-8)
    gram.diagonal().add_(ratio * scale)
    delta = torch.linalg.solve(gram, h_train.T @ (y_train - h_train @ prior_down.T)).T
    return (prior_down + delta).contiguous()


class NarrowedSwiGLU(nn.Module):
    def __init__(self, n_mid=6144, device="cuda"):
        super().__init__()
        self.n_mid = n_mid
        self.gate = nn.Parameter(torch.empty(n_mid, 5120, device=device))
        self.up = nn.Parameter(torch.empty(n_mid, 5120, device=device))
        self.down = nn.Parameter(torch.empty(5120, n_mid, device=device))

    @torch.no_grad()
    def init_from_teacher(self, ws, x_sample):
        h = torch.cat([F.silu(F.linear(t, ws[0])) * F.linear(t, ws[1]) for t in x_sample.split(256)])
        score = h.square().mean(0) * ws[2].square().sum(0)
        ids = score.argsort(descending=True, stable=True)[:self.n_mid].sort().values
        self.gate.copy_(ws[0][ids])
        self.up.copy_(ws[1][ids])
        self.down.copy_(ws[2][:, ids])

    def hidden(self, x):
        return F.silu(F.linear(x, self.gate)) * F.linear(x, self.up)

    def forward(self, x):
        return F.linear(self.hidden(x), self.down)

    @torch.no_grad()
    def eval_mode(self, x, mode):
        if mode == "fp32":
            return torch.cat([self.forward(t) for t in x.split(256)])
        fn = (lambda w: q4_dequant(w, GROUP)) if mode == "int4_g128" else (lambda w: dequantize_int4(*quantize_int4_row(w)))
        gq, uq, dq = fn(self.gate), fn(self.up), fn(self.down)
        return torch.cat([F.linear(F.silu(F.linear(t, gq)) * F.linear(t, uq), dq) for t in x.split(256)])

    def down_param(self):
        return self.down

    def spec(self):
        b = 2 * int4_storage_bytes(self.n_mid, 5120) + int4_storage_bytes(5120, self.n_mid)
        return {
            "params": sum(p.numel() for p in self.parameters()),
            "nominal_int4_g128_mib": (sum(p.numel() for p in self.parameters()) * 33 / 64) / 2**20,
            "aligned_storage_bytes": b,
            "aligned_storage_mib": b / 2**20,
            "macs_per_token": sum(p.numel() for p in self.parameters()),
            "sequential_depth": 2,
        }


class SharedEncSwiGLU(nn.Module):
    def __init__(self, rank, n_mid, device="cuda"):
        super().__init__()
        self.rank = rank
        self.n_mid = n_mid
        self.B = nn.Parameter(torch.empty(rank, 5120, device=device))
        self.A = nn.Parameter(torch.empty(n_mid, rank, device=device))
        self.C = nn.Parameter(torch.empty(n_mid, rank, device=device))
        self.D = nn.Parameter(torch.empty(5120, n_mid, device=device))

    @torch.no_grad()
    def init_from_teacher(self, ws, x_sample):
        h = torch.cat([F.silu(F.linear(t, ws[0])) * F.linear(t, ws[1]) for t in x_sample.split(256)])
        score = h.square().mean(0) * ws[2].square().sum(0)
        ids = score.argsort(descending=True, stable=True)[:self.n_mid].sort().values
        wg, wu, wd = ws[0][ids], ws[1][ids], ws[2][:, ids]
        s = x_sample.square().mean(0).sqrt().clamp_min(1e-4)
        stacked = torch.cat([wg * s, wu * s], dim=0)
        _, _, vh = torch.linalg.svd(stacked, full_matrices=False)
        basis = vh[:self.rank]
        self.B.copy_(basis / s)
        self.A.copy_((wg * s) @ basis.T)
        self.C.copy_((wu * s) @ basis.T)
        self.D.copy_(wd)

    def hidden(self, x):
        z = F.linear(x, self.B)
        return F.silu(F.linear(z, self.A)) * F.linear(z, self.C)

    def forward(self, x):
        return F.linear(self.hidden(x), self.D)

    @torch.no_grad()
    def eval_mode(self, x, mode):
        if mode == "fp32":
            return torch.cat([self.forward(t) for t in x.split(256)])
        fn = (lambda w: q4_dequant(w, GROUP)) if mode == "int4_g128" else (lambda w: dequantize_int4(*quantize_int4_row(w)))
        bq, aq, cq, dq = fn(self.B), fn(self.A), fn(self.C), fn(self.D)
        outs = []
        for t in x.split(256):
            z = F.linear(t, bq)
            outs.append(F.linear(F.silu(F.linear(z, aq)) * F.linear(z, cq), dq))
        return torch.cat(outs)

    def down_param(self):
        return self.D

    def spec(self):
        b = (
            int4_storage_bytes(self.rank, 5120)
            + 2 * int4_storage_bytes(self.n_mid, self.rank)
            + int4_storage_bytes(5120, self.n_mid)
        )
        return {
            "params": sum(p.numel() for p in self.parameters()),
            "nominal_int4_g128_mib": (sum(p.numel() for p in self.parameters()) * 33 / 64) / 2**20,
            "aligned_storage_bytes": b,
            "aligned_storage_mib": b / 2**20,
            "macs_per_token": sum(p.numel() for p in self.parameters()),
            "sequential_depth": 3,
        }


def prepare_init(model, ws, train_x, train_y, val_x, val_y):
    model.init_from_teacher(ws, train_x[:4096].cuda())
    with torch.no_grad():
        base_fp32 = eval_metrics(model.eval_mode(val_x.cuda(), "fp32"), val_y.cuda())
        base_int4 = eval_metrics(model.eval_mode(val_x.cuda(), "int4_g128"), val_y.cuda())
        h_tr = torch.cat([model.hidden(t.cuda()) for t in train_x[:8192].split(256)])
        y_tr = train_y[:8192].cuda()
        prior = model.down_param().detach().clone()
        best_ratio = None
        best_val = 0.5 * base_fp32["relative_l2"] + 0.5 * base_fp32["mean_token_relative_l2"]
        best_down = prior
        ridge_trials = []
        for ratio in (1e-3, 1e-2, 1e-1, 1.0):
            cand = ridge_compensate(h_tr, y_tr, prior, ratio)
            model.down_param().copy_(cand)
            mv = eval_metrics(model.eval_mode(val_x.cuda(), "fp32"), val_y.cuda())
            sc = 0.5 * mv["relative_l2"] + 0.5 * mv["mean_token_relative_l2"]
            ridge_trials.append({"ratio": ratio, "val_fp32": mv})
            if sc < best_val:
                best_val = sc
                best_ratio = ratio
                best_down = cand.clone()
        model.down_param().copy_(best_down)
        sel_fp32 = eval_metrics(model.eval_mode(val_x.cuda(), "fp32"), val_y.cuda())
        sel_int4 = eval_metrics(model.eval_mode(val_x.cuda(), "int4_g128"), val_y.cuda())
        init_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
    return init_state, {
        "uncomp_fp32": base_fp32,
        "uncomp_int4": base_int4,
        "selected_ridge_ratio": best_ratio,
        "ridge_trials": ridge_trials,
        "init_fp32": sel_fp32,
        "init_int4": sel_int4,
    }


def calibrate_lr(make_model, init_state, train_x, train_y, q_train, Q_mean, eps, val_x, val_y, base_rel, base_tok):
    lrs = (1e-5, 3e-5, 1e-4, 3e-4)
    trials = []
    # Fixed deterministic 128 batches of size 256
    g = torch.Generator().manual_seed(5500)
    batches = [torch.randperm(len(train_x), generator=g)[:256] for _ in range(128)]
    for lr in lrs:
        model = make_model()
        model.load_state_dict({k: v.cuda() for k, v in init_state.items()})
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
        grad_norms, rel_updates = [], []
        for idx in batches:
            xb, yb, qb = train_x[idx].cuda(), train_y[idx].cuda(), q_train[idx].cuda()
            opt.zero_grad(set_to_none=True)
            loss, _, _ = balanced_loss(model(xb), yb, qb, Q_mean, eps)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            grad_norms.append(gn)
            before = [p.detach().clone() for p in model.parameters()]
            opt.step()
            with torch.no_grad():
                upd = sum((p - b).square().sum() for p, b in zip(model.parameters(), before)).sqrt()
                pnorm = sum(b.square().sum() for b in before).sqrt().clamp_min(1e-8)
                rel_updates.append(float(upd / pnorm))
        with torch.no_grad():
            mv_fp32 = eval_metrics(model.eval_mode(val_x.cuda(), "fp32"), val_y.cuda())
            mv_int4 = eval_metrics(model.eval_mode(val_x.cuda(), "int4_g128"), val_y.cuda())
        score = 0.5 * (mv_fp32["relative_l2"] / base_rel) + 0.5 * (mv_fp32["mean_token_relative_l2"] / base_tok)
        trials.append({
            "lr": lr,
            "mean_grad_norm": sum(grad_norms) / len(grad_norms),
            "mean_rel_update": sum(rel_updates) / len(rel_updates),
            "val_fp32": mv_fp32,
            "val_int4": mv_int4,
            "selection_score": score,
        })
        del model, opt
        torch.cuda.empty_cache()
    best = min(trials, key=lambda t: t["selection_score"])
    return best["lr"], trials


def train_epochs(model, init_state, lr, epochs, train_x, train_y, q_train, Q_mean, eps, val_x, val_y, base_rel, base_tok, t0, deadline):
    model.load_state_dict({k: v.cuda() for k, v in init_state.items()})
    init_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    steps_per_epoch = len(train_x) // 256
    total_steps = epochs * steps_per_epoch
    warmup_steps = steps_per_epoch  # 1 epoch warmup

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + torch.cos(torch.tensor(prog * 3.141592653589793)).item())
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    with torch.no_grad():
        init_fp32 = eval_metrics(model.eval_mode(val_x.cuda(), "fp32"), val_y.cuda())
        init_int4 = eval_metrics(model.eval_mode(val_x.cuda(), "int4_g128"), val_y.cuda())
    best_fp32_score = max(init_fp32["relative_l2"] / base_rel, init_fp32["mean_token_relative_l2"] / base_tok)
    best_int4_score = max(init_int4["relative_l2"] / base_rel, init_int4["mean_token_relative_l2"] / base_tok)
    best_fp32_epoch = 0
    best_int4_epoch = 0
    best_int4_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
    best_fp32_metrics = init_fp32
    best_int4_metrics = init_int4

    curve = []
    step_count = 0
    epochs_done = 0
    for ep in range(1, epochs + 1):
        if time.monotonic() - t0 > deadline:
            break
        g = torch.Generator().manual_seed(55 + ep)
        perm = torch.randperm(len(train_x), generator=g)
        ep_tot, ep_lg, ep_lt = 0.0, 0.0, 0.0
        for start in range(0, len(train_x), 256):
            idx = perm[start:start + 256]
            xb, yb, qb = train_x[idx].cuda(), train_y[idx].cuda(), q_train[idx].cuda()
            opt.zero_grad(set_to_none=True)
            loss, lg, lt = balanced_loss(model(xb), yb, qb, Q_mean, eps)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_tot += float(loss)
            ep_lg += float(lg)
            ep_lt += float(lt)
            step_count += 1

        epochs_done = ep
        with torch.no_grad():
            mv_fp32 = eval_metrics(model.eval_mode(val_x.cuda(), "fp32"), val_y.cuda())
            mv_int4 = eval_metrics(model.eval_mode(val_x.cuda(), "int4_g128"), val_y.cuda())
        sc_fp32 = max(mv_fp32["relative_l2"] / base_rel, mv_fp32["mean_token_relative_l2"] / base_tok)
        sc_int4 = max(mv_int4["relative_l2"] / base_rel, mv_int4["mean_token_relative_l2"] / base_tok)
        if sc_fp32 < best_fp32_score:
            best_fp32_score, best_fp32_epoch, best_fp32_metrics = sc_fp32, ep, mv_fp32
        if sc_int4 < best_int4_score:
            best_int4_score, best_int4_epoch, best_int4_metrics = sc_int4, ep, mv_int4
            best_int4_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
        curve.append({
            "epoch": ep,
            "train_loss": ep_tot / steps_per_epoch,
            "train_l_global": ep_lg / steps_per_epoch,
            "train_l_token": ep_lt / steps_per_epoch,
            "val_fp32_rel_l2": mv_fp32["relative_l2"],
            "val_fp32_tok_l2": mv_fp32["mean_token_relative_l2"],
            "val_int4_rel_l2": mv_int4["relative_l2"],
            "val_int4_tok_l2": mv_int4["mean_token_relative_l2"],
        })
        print(
            f"  ep {ep:02d} | loss={ep_tot/steps_per_epoch:.4f} (g={ep_lg/steps_per_epoch:.4f}, t={ep_lt/steps_per_epoch:.4f}) | "
            f"fp32={mv_fp32['relative_l2']:.4f}/{mv_fp32['mean_token_relative_l2']:.4f} | "
            f"int4={mv_int4['relative_l2']:.4f}/{mv_int4['mean_token_relative_l2']:.4f}",
            flush=True,
        )

    model.load_state_dict({k: v.cuda() for k, v in best_int4_state.items()})
    with torch.no_grad():
        param_deltas = {
            n: float((p - init_params[n]).norm() / init_params[n].norm().clamp_min(1e-12))
            for n, p in model.named_parameters()
        }
        best_int4_row = eval_metrics(model.eval_mode(val_x.cuda(), "int4_row"), val_y.cuda())
    return {
        "epochs_completed": epochs_done,
        "optimizer_steps": step_count,
        "tokens_visited": step_count * 256,
        "best_fp32_epoch": best_fp32_epoch,
        "best_fp32_metrics": best_fp32_metrics,
        "best_fp32_norm_score": best_fp32_score,
        "best_int4_epoch": best_int4_epoch,
        "best_int4_metrics": best_int4_metrics,
        "best_int4_row_metrics": best_int4_row,
        "best_int4_norm_score": best_int4_score,
        "genuinely_trained": best_int4_epoch > 0 and all(v > 0 for v in param_deltas.values()),
        "param_relative_deltas": param_deltas,
        "curve": curve,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=27)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--extra-epochs", type=int, default=12)
    parser.add_argument("--deadline-seconds", type=float, default=1680.0)
    parser.add_argument("--output", type=Path, default=Path("experiments/m55/m55d_3_results.json"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.output.exists():
        raise FileExistsError(args.output)

    res_init = check_resources()
    disk_free_gib = shutil.disk_usage("/workspace").free / 2**30
    if disk_free_gib < 15.0:
        raise RuntimeError(f"Need >= 15 GiB free disk, got {disk_free_gib:.2f}")
    t0 = time.monotonic()

    ws = load_teacher_weights(args.layer, "cuda")
    train_x = torch.load(DATA / "train.pt", map_location="cpu", weights_only=True)
    train_y = torch.load(DATA / "train_teacher_y.pt", map_location="cpu", weights_only=True)
    val_x = torch.load(DATA / "validation.pt", map_location="cpu", weights_only=True)
    val_y = torch.load(DATA / "validation_teacher_y.pt", map_location="cpu", weights_only=True)

    dup_info = check_cross_split_duplicates(train_x, val_x)
    q_train = train_y.square().sum(dim=1)
    Q_mean = float(q_train.mean())
    eps = max(float(torch.quantile(q_train[q_train > 0], 0.01)), 1e-12)

    with torch.no_grad():
        val_y_cuda = val_y.cuda()
        g128_ws = [q4_dequant(w, GROUP) for w in ws]
        base_g128 = eval_metrics(torch.cat([dense_mlp(t.cuda(), g128_ws) for t in val_x.split(256)]), val_y_cuda)
        row_ws = [dequantize_int4(*quantize_int4_row(w)) for w in ws]
        base_row = eval_metrics(torch.cat([dense_mlp(t.cuda(), row_ws) for t in val_x.split(256)]), val_y_cuda)
        del g128_ws, row_ws
    base_rel, base_tok = base_g128["relative_l2"], base_g128["mean_token_relative_l2"]
    print(f"Baselines: G128={base_rel:.4f}/{base_tok:.4f} (1.25x={base_rel*1.25:.4f}/{base_tok*1.25:.4f})", flush=True)

    factories = {
        "A_narrowed_swiglu_6144": lambda: NarrowedSwiGLU(6144, "cuda"),
        "B_shared_enc_r2048_m8192": lambda: SharedEncSwiGLU(2048, 8192, "cuda"),
        "C_shared_enc_r3072_m6144": lambda: SharedEncSwiGLU(3072, 6144, "cuda"),
    }

    arch_results = {}
    for name, make_fn in factories.items():
        if time.monotonic() - t0 > args.deadline_seconds:
            break
        print(f"\n=== {name} ===", flush=True)
        model = make_fn()
        spec = model.spec()
        init_state, init_info = prepare_init(model, ws, train_x, train_y, val_x, val_y)
        del model
        torch.cuda.empty_cache()

        sel_lr, lr_trials = calibrate_lr(make_fn, init_state, train_x, train_y, q_train, Q_mean, eps, val_x, val_y, base_rel, base_tok)
        print(f"Selected LR: {sel_lr}", flush=True)

        model = make_fn()
        train_info = train_epochs(
            model, init_state, sel_lr, args.epochs, train_x, train_y, q_train, Q_mean, eps,
            val_x, val_y, base_rel, base_tok, t0, args.deadline_seconds,
        )
        arch_results[name] = {
            "spec": spec,
            "initialization": init_info,
            "lr_calibration": {"selected_lr": sel_lr, "trials": lr_trials},
            "main_training": train_info,
        }
        del model
        torch.cuda.empty_cache()

    # Allocate remaining time to the best candidate
    best_name = min(arch_results, key=lambda k: arch_results[k]["main_training"]["best_int4_norm_score"])
    if time.monotonic() - t0 < args.deadline_seconds - 60 and args.extra_epochs > 0:
        print(f"\n=== Extended training for best candidate: {best_name} ===", flush=True)
        make_fn = factories[best_name]
        model = make_fn()
        init_state, _ = prepare_init(model, ws, train_x, train_y, val_x, val_y)
        sel_lr = arch_results[best_name]["lr_calibration"]["selected_lr"]
        ext_info = train_epochs(
            model, init_state, sel_lr, args.epochs + args.extra_epochs,
            train_x, train_y, q_train, Q_mean, eps, val_x, val_y, base_rel, base_tok, t0, args.deadline_seconds,
        )
        arch_results[best_name]["extended_training"] = ext_info
        del model
        torch.cuda.empty_cache()

    out = {
        "experiment": "M55D-3",
        "layer": args.layer,
        "dataset": {"dir": str(DATA), "duplicates": dup_info, "Q_mean": Q_mean, "eps": eps},
        "baselines": {
            "dense_fp32": eval_metrics(val_y.cuda(), val_y.cuda()),
            "dense_int4_g128": base_g128,
            "dense_int4_per_row": base_row,
            "acceptance_1_25x": {"relative_l2": base_rel * 1.25, "mean_token_relative_l2": base_tok * 1.25},
        },
        "architectures": arch_results,
        "best_candidate": best_name,
        "runtime_seconds": time.monotonic() - t0,
        "resources_init": res_init,
        "telemetry": telemetry("cuda"),
        "disk_free_gib_after": shutil.disk_usage("/workspace").free / 2**30,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False))
    print(f"Saved {args.output} in {out['runtime_seconds']:.1f}s")


if __name__ == "__main__":
    main()
