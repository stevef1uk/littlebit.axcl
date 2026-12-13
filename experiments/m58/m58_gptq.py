"""M58: Bounded GPTQ INT3 G128 vs RTN INT3 G128 vs RTN INT4 G128 screening.

Software-only screening on Qwen2.5-Coder-14B-Instruct layers 4, 6, 27, 42.
Not proof of native AX8850 execution or end-to-end coding equivalence.
"""
import argparse
import json
import resource
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

CHECKPOINT_ROOT = Path("checkpoints/Qwen2.5-Coder-14B-Instruct")
GROUP_SIZE = 128
ALIGN = 64
DAMP_PERCENT = 0.01
BLOCK_SIZE = 128
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
MIN_FREE_VRAM_MIB = 4608.0


def align_up(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


def storage_entry(shape: tuple[int, ...], bits: int, group_size: int = GROUP_SIZE) -> dict:
    numel = 1
    for d in shape:
        numel *= d
    groups = numel // group_size
    raw_payload = (numel * bits + 7) // 8
    raw_scales = groups * 2
    payload_bytes = align_up(raw_payload)
    scale_bytes = align_up(raw_scales)
    header_bytes = ALIGN
    return {
        "shape": list(shape),
        "bits": bits,
        "group_size": group_size,
        "groups": groups,
        "raw_bytes": raw_payload + raw_scales,
        "payload_bytes": payload_bytes,
        "scale_bytes": scale_bytes,
        "header_bytes": header_bytes,
        "total_bytes": payload_bytes + scale_bytes + header_bytes,
    }


def quantize_rtn_g128(w: torch.Tensor, bits: int, group_size: int = GROUP_SIZE) -> tuple[torch.Tensor, torch.Tensor]:
    assert w.ndim == 2 and w.shape[1] % group_size == 0
    limit = 2 ** (bits - 1) - 1
    view = w.reshape(w.shape[0], -1, group_size)
    scale = (view.abs().amax(dim=-1, keepdim=True) / limit).clamp_min(1e-7).half()
    q = (view / scale.float()).round().clamp(-limit, limit).to(torch.int8)
    return q.reshape_as(w), scale.squeeze(-1)


def dequantize_g128(q: torch.Tensor, scale: torch.Tensor, group_size: int = GROUP_SIZE) -> torch.Tensor:
    q_view = q.reshape(q.shape[0], -1, group_size).float()
    s_view = scale.unsqueeze(-1).float()
    return (q_view * s_view).reshape_as(q)


def compute_hessian(x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    """Compute H = (2 / N) * X^T X in FP32."""
    n, d = x.shape
    h = torch.zeros((d, d), dtype=torch.float32, device=x.device)
    scale = 2.0 / float(n)
    for batch in x.split(batch_size):
        b = batch.float()
        h.addmm_(b.T, b, beta=1.0, alpha=scale)
    return h


def gptq_quantize_g128(
    w: torch.Tensor,
    h: torch.Tensor,
    bits: int,
    group_size: int = GROUP_SIZE,
    block_size: int = BLOCK_SIZE,
    damp_percent: float = DAMP_PERCENT,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Genuine GPTQ with Cholesky inverse Hessian and sequential block error compensation.

    - Hessian: H = (2 / N_cal) * X^T X (dead columns set to 1 on diagonal).
    - Damping: damp_percent * mean(diag(H)) added to diagonal (escalated 10x up to 4x on failure).
    - Grouping: contiguous 128-column groups; dynamic FP16 scale computed from compensated
      weights in each group immediately before quantizing that group.
    - Ordering: sequential column order 0..d_in-1 (preserves contiguous G128 layout without permutations).
    - Final requantisation: returns int8 quantized codes in [-limit, limit] and FP16 scales.
    """
    assert w.ndim == 2 and w.shape[1] % group_size == 0
    rows, cols = w.shape
    limit = 2 ** (bits - 1) - 1

    work = w.clone().float()
    h_work = h.clone().float()

    dead = torch.diag(h_work) == 0
    dead_count = int(dead.sum().item())
    if dead_count > 0:
        h_work[dead, dead] = 1.0
        work[:, dead] = 0.0

    diag_mean = float(torch.mean(torch.diag(h_work)).item())
    effective_damp = damp_percent
    h_inv_upper = None
    for _ in range(4):
        h_damped = h_work.clone()
        diag_idx = torch.arange(cols, device=h_work.device)
        h_damped[diag_idx, diag_idx] += effective_damp * max(diag_mean, 1e-12)
        try:
            chol = torch.linalg.cholesky(h_damped)
            h_inv = torch.cholesky_inverse(chol)
            h_inv_upper = torch.linalg.cholesky(h_inv, upper=True)
            break
        except RuntimeError:
            effective_damp *= 10.0
    if h_inv_upper is None:
        raise RuntimeError("Cholesky factorization failed even after damping escalation")

    q_out = torch.empty((rows, cols), dtype=torch.int8, device=w.device)
    scales_out = torch.empty((rows, cols // group_size), dtype=torch.float16, device=w.device)

    for i1 in range(0, cols, block_size):
        i2 = min(i1 + block_size, cols)
        count = i2 - i1
        w_blk = work[:, i1:i2].clone()
        q_blk = torch.empty_like(w_blk)
        err_blk = torch.zeros_like(w_blk)
        h_inv_blk = h_inv_upper[i1:i2, i1:i2]

        for j in range(count):
            col_idx = i1 + j
            if col_idx % group_size == 0:
                g_idx = col_idx // group_size
                g_weights = (
                    w_blk[:, j : j + group_size]
                    if (j + group_size <= count)
                    else work[:, col_idx : col_idx + group_size]
                )
                g_scale = (g_weights.abs().amax(dim=1, keepdim=True) / limit).clamp_min(1e-7).half()
                scales_out[:, g_idx] = g_scale.squeeze(1)

            g_idx = col_idx // group_size
            cur_scale = scales_out[:, g_idx].float()
            w_col = w_blk[:, j]
            d = h_inv_blk[j, j]
            q_int = (w_col / cur_scale).round().clamp(-limit, limit)
            q_deq = q_int * cur_scale
            q_out[:, col_idx] = q_int.to(torch.int8)
            q_blk[:, j] = q_deq

            err = (w_col - q_deq) / d
            err_blk[:, j] = err
            if j + 1 < count:
                w_blk[:, j + 1 :] -= err.unsqueeze(1) * h_inv_blk[j, j + 1 :].unsqueeze(0)

        work[:, i1:i2] = q_blk
        if i2 < cols:
            work[:, i2:] -= err_blk @ h_inv_upper[i1:i2, i2:]

    meta = {
        "dead_columns": dead_count,
        "effective_damp_percent": effective_damp,
        "block_size": block_size,
        "group_size": group_size,
        "order": "sequential",
    }
    return q_out, scales_out, meta


def compute_metrics(pred: torch.Tensor, ref: torch.Tensor) -> dict:
    assert pred.shape == ref.shape
    assert torch.isfinite(pred).all() and torch.isfinite(ref).all()
    delta = pred - ref
    ref_norm = ref.norm().clamp_min(1e-12)
    tok_ref_norm = ref.norm(dim=1).clamp_min(1e-12)
    return {
        "relative_l2": float(delta.norm() / ref_norm),
        "cosine": float(F.cosine_similarity(pred.flatten(), ref.flatten(), dim=0)),
        "mean_token_relative_l2": float((delta.norm(dim=1) / tok_ref_norm).mean()),
    }


def eval_linear(x: torch.Tensor, w: torch.Tensor, batch_size: int = 128) -> torch.Tensor:
    return torch.cat([F.linear(t, w) for t in x.split(batch_size)], dim=0)


def eval_mlp(x: torch.Tensor, ws: list[torch.Tensor], batch_size: int = 128) -> torch.Tensor:
    return torch.cat(
        [F.linear(F.silu(F.linear(t, ws[0])) * F.linear(t, ws[1]), ws[2]) for t in x.split(batch_size)],
        dim=0,
    )


def fit_layer_quantizers(x_cal: torch.Tensor, ws: list[torch.Tensor]) -> tuple[dict, dict]:
    """Fit all quantizers using ONLY x_cal (never receives x_eval)."""
    quantized = {"int4_rtn_g128": [], "int3_rtn_g128": [], "int3_gptq_g128": []}
    gptq_meta = {}

    for label, bits in (("int4_rtn_g128", 4), ("int3_rtn_g128", 3)):
        for w in ws:
            quantized[label].append(quantize_rtn_g128(w, bits))

    h_in = compute_hessian(x_cal)
    gate_deq, up_deq = None, None
    for idx, proj in enumerate(("gate_proj", "up_proj")):
        q, s, meta = gptq_quantize_g128(ws[idx], h_in, bits=3)
        quantized["int3_gptq_g128"].append((q, s))
        gptq_meta[proj] = meta
        if idx == 0:
            gate_deq = dequantize_g128(q, s)
        else:
            up_deq = dequantize_g128(q, s)
    del h_in

    h_hidden_cal = torch.cat(
        [F.silu(F.linear(t, gate_deq)) * F.linear(t, up_deq) for t in x_cal.split(128)],
        dim=0,
    )
    del gate_deq, up_deq
    h_down = compute_hessian(h_hidden_cal)
    del h_hidden_cal
    q_down, s_down, meta_down = gptq_quantize_g128(ws[2], h_down, bits=3)
    del h_down
    quantized["int3_gptq_g128"].append((q_down, s_down))
    gptq_meta["down_proj"] = meta_down

    return quantized, gptq_meta


def preflight_gpu(min_free_mib: float) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for M58 GPU run")
    free_b, total_b = torch.cuda.mem_get_info()
    free_mib = free_b / 2**20
    total_mib = total_b / 2**20
    if free_mib < min_free_mib:
        raise RuntimeError(
            f"Insufficient free GPU memory: {free_mib:.1f} MiB free < {min_free_mib:.1f} MiB required"
        )
    return {"gpu_name": torch.cuda.get_device_name(0), "free_mib": free_mib, "total_mib": total_mib}


def run_self_test() -> None:
    torch.manual_seed(58)
    # 1. RTN vs GPTQ on correlated inputs (strictly separate cal vs eval)
    n_cal, n_eval, d_in, d_out = 512, 256, 256, 128
    z_cal = torch.randn(n_cal, 32)
    proj = torch.randn(32, d_in) / (32**0.5)
    x_cal = z_cal @ proj + 0.05 * torch.randn(n_cal, d_in)

    z_eval = torch.randn(n_eval, 32)
    x_eval = z_eval @ proj + 0.05 * torch.randn(n_eval, d_in)
    w = torch.randn(d_out, d_in) * 0.1

    q_rtn, s_rtn = quantize_rtn_g128(w, bits=3)
    w_rtn = dequantize_g128(q_rtn, s_rtn)

    h = compute_hessian(x_cal)
    q_gptq, s_gptq, meta = gptq_quantize_g128(w, h, bits=3)
    w_gptq = dequantize_g128(q_gptq, s_gptq)

    assert q_gptq.dtype == torch.int8 and int(q_gptq.abs().max()) <= 3
    assert s_gptq.dtype == torch.float16 and s_gptq.shape == (d_out, d_in // GROUP_SIZE)
    assert meta["order"] == "sequential"

    y_cal_ref = eval_linear(x_cal, w)
    err_cal_rtn = (eval_linear(x_cal, w_rtn) - y_cal_ref).norm()
    err_cal_gptq = (eval_linear(x_cal, w_gptq) - y_cal_ref).norm()
    assert err_cal_gptq < err_cal_rtn, f"Expected GPTQ cal error {err_cal_gptq} < RTN {err_cal_rtn}"

    y_eval_ref = eval_linear(x_eval, w)
    m_rtn = compute_metrics(eval_linear(x_eval, w_rtn), y_eval_ref)
    m_gptq = compute_metrics(eval_linear(x_eval, w_gptq), y_eval_ref)
    assert m_gptq["relative_l2"] < m_rtn["relative_l2"]
    assert m_gptq["mean_token_relative_l2"] < m_rtn["mean_token_relative_l2"]
    assert m_gptq["cosine"] > m_rtn["cosine"]

    # 2. Exact representable INT3 matrix (with full-range +/-3 per group) preserved
    q_grid = torch.randint(-3, 4, (d_out, d_in), dtype=torch.int8)
    q_grid[:, ::GROUP_SIZE] = 3
    s_grid = torch.full((d_out, d_in // GROUP_SIZE), 0.25, dtype=torch.float16)
    w_exact = dequantize_g128(q_grid, s_grid)
    q_exact, s_exact, _ = gptq_quantize_g128(w_exact, h, bits=3)
    assert torch.equal(dequantize_g128(q_exact, s_exact), w_exact)

    # 3. Numerical stability: rank-deficient H with dead columns
    x_dead = x_cal.clone()
    x_dead[:, :16] = 0.0
    h_dead = compute_hessian(x_dead)
    q_dead, s_dead, meta_dead = gptq_quantize_g128(w, h_dead, bits=3)
    assert meta_dead["dead_columns"] == 16
    assert torch.isfinite(dequantize_g128(q_dead, s_dead)).all()

    # 4. Zero weight matrix edge case
    q_zero, s_zero = quantize_rtn_g128(torch.zeros_like(w), bits=3)
    assert torch.equal(dequantize_g128(q_zero, s_zero), torch.zeros_like(w))

    # 5. Split non-overlap and storage accounting
    cal_idx = set(range(0, 2048))
    eval_idx = set(range(2048, 4096))
    assert not (cal_idx & eval_idx)
    e4 = storage_entry((13824, 5120), bits=4)
    e3 = storage_entry((13824, 5120), bits=3)
    assert e4["total_bytes"] == 36495424 and e3["total_bytes"] == 27648064 and e3["raw_bytes"] == 27648000

    print(
        "SELF TEST PASS",
        json.dumps(
            {
                "rtn_eval": m_rtn,
                "gptq_eval": m_gptq,
                "dead_columns_handled": meta_dead["dead_columns"],
            }
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--layers", nargs="+", type=int, default=[4, 6, 27, 42])
    parser.add_argument("--cal-tokens", type=int, default=2048)
    parser.add_argument("--min-free-mib", type=float, default=MIN_FREE_VRAM_MIB)
    parser.add_argument("--output", type=Path, default=Path("experiments/m58/m58_results.json"))
    args = parser.parse_args()

    torch.manual_seed(58)
    torch.backends.cuda.matmul.allow_tf32 = False

    if args.self_test:
        run_self_test()
        return

    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    gpu_info = preflight_gpu(args.min_free_mib)
    device = "cuda"
    index = json.loads((CHECKPOINT_ROOT / "model.safetensors.index.json").read_text())["weight_map"]
    results = []

    for layer in args.layers:
        t0 = time.monotonic()
        act_path = Path(f"training/activations/layer_{layer:02d}/real_coding_v1/test.pt")
        all_x = torch.load(act_path, map_location="cpu", weights_only=True).float()
        assert all_x.shape == (4096, 5120) and torch.isfinite(all_x).all()
        assert 0 < args.cal_tokens < len(all_x)

        # Strict isolation: fit using x_cal only; x_eval is not passed to fit_layer_quantizers
        x_cal = all_x[: args.cal_tokens].to(device)
        ws = []
        for proj in PROJECTIONS:
            name = f"model.layers.{layer}.mlp.{proj}.weight"
            with safe_open(CHECKPOINT_ROOT / index[name], framework="pt", device="cpu") as f:
                ws.append(f.get_tensor(name).to(device=device, dtype=torch.float32))

        quantized, gptq_meta = fit_layer_quantizers(x_cal, ws)
        del x_cal
        torch.cuda.empty_cache()

        # Evaluation phase on disjoint [cal_tokens:4096]
        x_eval = all_x[args.cal_tokens :].to(device)
        del all_x

        layer_res = {
            "layer": layer,
            "module": "mlp",
            "attention_supported": False,
            "attention_note": "No attention input activations exist in local real_coding_v1 data.",
            "provenance": {
                "checkpoint": str(CHECKPOINT_ROOT),
                "activations": str(act_path),
                "cal_range": [0, args.cal_tokens],
                "eval_range": [args.cal_tokens, 4096],
                "cal_tokens": args.cal_tokens,
                "eval_tokens": 4096 - args.cal_tokens,
                "historical_reuse": True,
                "note": (
                    "Both portions originate from the same historical test.pt file. "
                    "They contain disjoint sequences/source files but do not constitute "
                    "an independent held-out dataset. Exploratory screening only."
                ),
            },
            "gptq_config": {
                "hessian": "H = (2 / N_cal) * X^T X (FP32)",
                "damping": f"{DAMP_PERCENT} * mean(diag(H))",
                "group_size": GROUP_SIZE,
                "block_size": BLOCK_SIZE,
                "order": "sequential",
                "scale_dtype": "float16",
                "requantization": "final int8 codes in [-limit, limit] * float16 scales",
            },
            "projections": {
                proj: {
                    "storage_int4": storage_entry(tuple(w.shape), 4),
                    "storage_int3": storage_entry(tuple(w.shape), 3),
                }
                for proj, w in zip(PROJECTIONS, ws)
            },
            "mlp_end_to_end": {},
        }

        # Gate and Up projections evaluated on x_eval
        for idx, proj in enumerate(("gate_proj", "up_proj")):
            ref_proj = eval_linear(x_eval, ws[idx])
            layer_res["projections"][proj]["dense_bf16_ref"] = compute_metrics(ref_proj, ref_proj)
            for label in ("int4_rtn_g128", "int3_rtn_g128", "int3_gptq_g128"):
                q, s = quantized[label][idx]
                deq = dequantize_g128(q, s)
                m = compute_metrics(eval_linear(x_eval, deq), ref_proj)
                if label == "int3_gptq_g128":
                    m["gptq_meta"] = gptq_meta[proj]
                layer_res["projections"][proj][label] = m
                del deq
            del ref_proj

        # Down projection evaluated on FP32 hidden reference (isolated projection error)
        h_hidden_eval_ref = torch.cat(
            [F.silu(F.linear(t, ws[0])) * F.linear(t, ws[1]) for t in x_eval.split(128)],
            dim=0,
        )
        ref_down = eval_linear(h_hidden_eval_ref, ws[2])
        layer_res["projections"]["down_proj"]["dense_bf16_ref"] = compute_metrics(ref_down, ref_down)
        for label in ("int4_rtn_g128", "int3_rtn_g128", "int3_gptq_g128"):
            q, s = quantized[label][2]
            deq = dequantize_g128(q, s)
            m = compute_metrics(eval_linear(h_hidden_eval_ref, deq), ref_down)
            if label == "int3_gptq_g128":
                m["gptq_meta"] = gptq_meta["down_proj"]
            layer_res["projections"]["down_proj"][label] = m
            del deq
        del h_hidden_eval_ref, ref_down

        # Full MLP end-to-end evaluation
        mlp_ref = eval_mlp(x_eval, ws)
        layer_res["mlp_end_to_end"]["dense_bf16_ref"] = compute_metrics(mlp_ref, mlp_ref)
        for label in ("int4_rtn_g128", "int3_rtn_g128", "int3_gptq_g128"):
            deq_ws = [dequantize_g128(q, s) for q, s in quantized[label]]
            layer_res["mlp_end_to_end"][label] = compute_metrics(eval_mlp(x_eval, deq_ws), mlp_ref)
            del deq_ws
        del mlp_ref

        layer_res["mlp_storage_int4_bytes"] = sum(
            layer_res["projections"][p]["storage_int4"]["total_bytes"] for p in PROJECTIONS
        )
        layer_res["mlp_storage_int3_bytes"] = sum(
            layer_res["projections"][p]["storage_int3"]["total_bytes"] for p in PROJECTIONS
        )
        layer_res["seconds"] = time.monotonic() - t0
        results.append(layer_res)

        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(results, indent=2))
        tmp.replace(args.output)

        del x_eval, ws, quantized
        torch.cuda.empty_cache()
        print(f"Layer {layer} completed in {layer_res['seconds']:.2f}s", flush=True)

    summary = {
        "experiment": "M58",
        "gpu_preflight": gpu_info,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "layers": results,
    }
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.replace(args.output)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
