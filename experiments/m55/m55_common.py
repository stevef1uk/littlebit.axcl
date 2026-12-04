"""M55 shared helpers, baselines, metrics, and dataset split management."""
import json
import math
import resource
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("checkpoints/Qwen2.5-Coder-14B-Instruct")
GROUP = 128
ALIGN = 64


def align(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def check_resources():
    avail_mib = int(next(
        line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )) / 1024
    if avail_mib < 8192:
        raise RuntimeError(f"Need >= 8192 MiB MemAvailable, got {avail_mib:.0f} MiB")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for M55 GPU experiments")
    free_b, total_b = torch.cuda.mem_get_info()
    if free_b < 8 * 2**30:
        raise RuntimeError(f"Need >= 8 GiB free VRAM, got {free_b / 2**20:.0f} MiB")
    torch.cuda.set_per_process_memory_fraction(0.75)
    torch.backends.cuda.matmul.allow_tf32 = False
    return {"mem_available_mib": avail_mib, "gpu_free_mib": free_b / 2**20, "gpu_total_mib": total_b / 2**20}


def telemetry(device):
    out = {"peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    if device == "cuda":
        out["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        out["peak_cuda_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    return out


def quantize_int4(w, group=GROUP):
    """Symmetric INT4 quantization with FP16-rounded scales (positive min)."""
    assert w.ndim == 2
    eff_group = min(w.shape[1], group)
    assert w.shape[1] % eff_group == 0
    view = w.reshape(w.shape[0], -1, eff_group)
    scale = (view.abs().amax(-1, keepdim=True) / 7.0).clamp_min(1e-7).half()
    q = (view / scale.float()).round().clamp(-7, 7).to(torch.int8)
    return q, scale


def quantize_int4_row(w):
    assert w.ndim == 2
    view = w.reshape(w.shape[0], 1, w.shape[1])
    scale = (view.abs().amax(-1, keepdim=True) / 7.0).clamp_min(1e-7).half()
    q = (view / scale.float()).round().clamp(-7, 7).to(torch.int8)
    return q, scale


def dequantize_int4(q, scale):
    return (q.float() * scale.float()).reshape(q.shape[0], -1)


def q4_dequant(w, group=GROUP):
    return dequantize_int4(*quantize_int4(w, group))


def load_weights(layer, device):
    index = json.loads((ROOT / "model.safetensors.index.json").read_text())["weight_map"]
    ws = []
    for branch in ("gate", "up", "down"):
        name = f"model.layers.{layer}.mlp.{branch}_proj.weight"
        with safe_open(ROOT / index[name], framework="pt", device="cpu") as f:
            ws.append(f.get_tensor(name).to(device=device, dtype=torch.float32))
    return ws


def load_splits(layer, device):
    source = Path(f"training/activations/layer_{layer:02d}/real_coding_v1/test.pt")
    all_x = torch.load(source, map_location="cpu", weights_only=True).float().to(device)
    assert all_x.shape == (4096, 5120)
    fit, val, ev = all_x[:1024], all_x[1024:2048], all_x[2048:4096]
    meta = {
        "source": str(source),
        "fit_range": [0, 1024],
        "validation_range": [1024, 2048],
        "evaluation_range": [2048, 4096],
        "fit_tokens": len(fit),
        "validation_tokens": len(val),
        "evaluation_tokens": len(ev),
        "historical_reuse": True,
        "note": "Disjoint ranges from historical test.pt; evaluation is not an independent final test.",
    }
    return fit, val, ev, meta


def dense_mlp(x, ws):
    return torch.cat([
        F.linear(F.silu(F.linear(t, ws[0])) * F.linear(t, ws[1]), ws[2])
        for t in x.split(128)
    ])


def metrics(value, reference):
    delta = value - reference
    token_err = delta.norm(dim=1) / reference.norm(dim=1).clamp_min(1e-12)
    return {
        "relative_l2": float(delta.norm() / reference.norm().clamp_min(1e-12)),
        "mean_token_relative_l2": float(token_err.mean()),
        "token_p50_relative_l2": float(token_err.quantile(0.50)),
        "token_p95_relative_l2": float(token_err.quantile(0.95)),
        "token_max_relative_l2": float(token_err.max()),
        "mean_token_cosine": float(F.cosine_similarity(value, reference, dim=1).mean()),
    }


def dense_baselines(ws, ev, teacher_eval):
    out = {"dense_fp32": metrics(teacher_eval, teacher_eval)}
    g128_ws = [q4_dequant(w, GROUP) for w in ws]
    out["dense_int4_g128"] = metrics(dense_mlp(ev, g128_ws), teacher_eval)
    row_ws = [dequantize_int4(*quantize_int4_row(w)) for w in ws]
    out["dense_int4_per_output_channel"] = metrics(dense_mlp(ev, row_ws), teacher_eval)
    del g128_ws, row_ws
    return out
