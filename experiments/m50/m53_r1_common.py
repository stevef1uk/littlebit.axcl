"""Shared, corrected M53-R1 quantization and accounting helpers."""
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("checkpoints/Qwen2.5-Coder-14B-Instruct")
GROUP = 128
ALIGN = 64


def align(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def scale_for(view, bits):
    limit = 2 ** (bits - 1) - 1
    raw = view.abs().amax(-1, keepdim=True) / limit
    return raw.clamp_min(1e-8).half()


def quantize_g128(w, bits):
    assert w.ndim == 2 and w.shape[1] % GROUP == 0
    view = w.reshape(w.shape[0], -1, GROUP)
    scale = scale_for(view, bits)
    limit = 2 ** (bits - 1) - 1
    q = (view / scale.float()).round().clamp(-limit, limit)
    return q.to(torch.int8), scale


def quantize_row(w, bits=4):
    view = w.reshape(w.shape[0], -1)
    scale = (view.abs().amax(-1, keepdim=True) / (2 ** (bits - 1) - 1)).clamp_min(1e-8).half()
    q = (view / scale.float()).round().clamp(-(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
    return q.to(torch.int8), scale


def dequantize(q, scale):
    return (q.float() * scale.float()).reshape(q.shape[0], -1)


def mixed_mask(scores, fraction):
    units = scores.numel()
    keep = max(1, min(units, round(units * fraction)))
    ids = scores.reshape(-1).argsort(descending=True, stable=True)[:keep]
    mask = torch.zeros(units, dtype=torch.bool, device=scores.device)
    mask[ids] = True
    return mask.reshape_as(scores)


def mixed_quantize(w, mask, low_bits=3):
    """Quantize with a fixed group mask; mask shape is [rows, groups]."""
    view = w.reshape(w.shape[0], -1, GROUP)
    low_scale = scale_for(view, low_bits)
    high_scale = scale_for(view, 4)
    bits = torch.where(mask[..., None], torch.full_like(low_scale, 4), torch.full_like(low_scale, low_bits))
    scale = torch.where(mask[..., None], high_scale, low_scale)
    limit = torch.where(bits == 4, torch.full_like(bits, 7), torch.full_like(bits, 2 ** (low_bits - 1) - 1))
    q = (view / scale.float()).round().clamp(-limit, limit).to(torch.int8)
    return q, scale.half()


def mixed_dequant(q, scale):
    return (q.float() * scale.float()).reshape(q.shape[0], -1)


def group_importance(x, ws):
    """Activation-weighted group scores for gate, up, and down."""
    input_energy = x.square().mean(0)
    hidden = torch.cat([
        F.silu(F.linear(t, ws[0])) * F.linear(t, ws[1])
        for t in x.split(128)
    ])
    energies = (input_energy, input_energy, hidden.square().mean(0))
    scores = []
    for w, energy in zip(ws, energies):
        scores.append((w.square() * energy.unsqueeze(0)).reshape(w.shape[0], -1, GROUP).sum(-1))
    return scores


def mlp(x, ws):
    return F.linear(F.silu(F.linear(x, ws[0])) * F.linear(x, ws[1]), ws[2])


def run(x, ws):
    return torch.cat([mlp(t, ws) for t in x.split(128)])


def hidden(x, ws):
    return torch.cat([
        F.silu(F.linear(t, ws[0])) * F.linear(t, ws[1])
        for t in x.split(128)
    ])


def metrics(value, reference):
    delta = value - reference
    return {
        "relative_l2": float(delta.norm() / reference.norm().clamp_min(1e-12)),
        "cosine": float(F.cosine_similarity(value.flatten(), reference.flatten(), dim=0)),
        "mean_token_relative_l2": float(
            (delta.norm(dim=1) / reference.norm(dim=1).clamp_min(1e-12)).mean()
        ),
    }


def load_weights(layer, device):
    index = __import__("json").loads((ROOT / "model.safetensors.index.json").read_text())["weight_map"]
    result = []
    for branch in ("gate", "up", "down"):
        name = f"model.layers.{layer}.mlp.{branch}_proj.weight"
        with safe_open(ROOT / index[name], framework="pt", device="cpu") as f:
            result.append(f.get_tensor(name).to(device=device, dtype=torch.float32))
    return result


def storage_for_masks(ws, masks, low_bits=3):
    entries = []
    for w, mask in zip(ws, masks):
        groups = w.shape[1] // GROUP
        units = w.shape[0] * groups
        selected = int(mask.sum())
        payload_bits = (units - selected) * GROUP * low_bits + selected * GROUP * 4
        entry = {
            "shape": list(w.shape),
            "groups": groups,
            "int4_groups": selected,
            "total_groups": units,
            "payload_bytes": align((payload_bits + 7) // 8),
            "scale_bytes": align(units * 2),
            "mask_bytes": align(math.ceil(units / 8)),
            "index_bytes": align(selected * 4),
            "header_bytes": ALIGN,
        }
        entry["total_bytes"] = sum(entry[k] for k in (
            "payload_bytes", "scale_bytes", "mask_bytes", "index_bytes", "header_bytes"
        ))
        entries.append(entry)
    return entries


def storage_uniform_g128(ws, bits):
    entries = []
    for w in ws:
        groups = w.numel() // GROUP
        entry = {
            "shape": list(w.shape),
            "payload_bytes": align((w.numel() * bits + 7) // 8),
            "scale_bytes": align(groups * 2),
            "header_bytes": ALIGN,
        }
        entry["total_bytes"] = sum(entry[k] for k in (
            "payload_bytes", "scale_bytes", "header_bytes"
        ))
        entries.append(entry)
    return entries


def storage_uniform_row(ws, bits=4):
    entries = []
    for w in ws:
        entry = {
            "shape": list(w.shape),
            "payload_bytes": align((w.numel() * bits + 7) // 8),
            "scale_bytes": align(w.shape[0] * 2),
            "header_bytes": ALIGN,
        }
        entry["total_bytes"] = sum(entry[k] for k in (
            "payload_bytes", "scale_bytes", "header_bytes"
        ))
        entries.append(entry)
    return entries


def self_test():
    torch.manual_seed(53)
    x = torch.randn(96, 256)
    teacher_w = [torch.randn(256, 256), torch.randn(256, 256), torch.randn(256, 256)]
    score = group_importance(x, teacher_w)
    masks = [mixed_mask(s, 0.4) for s in score]
    q, scale = mixed_quantize(teacher_w[0], masks[0])
    assert torch.all(scale == scale.half())
    q_groups = q.reshape(-1, GROUP)
    assert int(q_groups[masks[0].reshape(-1)].abs().max()) <= 7
    assert int(q_groups[(~masks[0]).reshape(-1)].abs().max()) <= 3
    packed = storage_for_masks(teacher_w, masks)
    assert all(e["total_bytes"] >= e["payload_bytes"] + e["scale_bytes"] for e in packed)
    requant_q, requant_s = mixed_quantize(teacher_w[0] + 0.01, masks[0])
    assert requant_q.shape == q.shape and requant_s.shape == scale.shape
    assert packed[0]["total_bytes"] == sum(packed[0][k] for k in (
        "payload_bytes", "scale_bytes", "mask_bytes", "index_bytes", "header_bytes"
    ))
    h = torch.randn(96, 256)
    prior = torch.randn(256, 256)
    target = h @ (prior + 0.01 * torch.randn_like(prior)).T
    gram = h @ h.T
    gram.diagonal().add_(1e-3 * gram.diagonal().mean())
    fitted = prior + torch.linalg.solve(gram, target - h @ prior.T).T @ h
    assert (h @ fitted.T - target).norm() < (h @ prior.T - target).norm()
    own = h @ prior.T
    own_fit = prior + torch.linalg.solve(gram, own - h @ prior.T).T @ h
    assert (own_fit - prior).norm() < 1e-3
    fit = set(range(0, 16))
    val = set(range(16, 24))
    ev = set(range(24, 32))
    assert not fit & val and not fit & ev and not val & ev
    print("SELF TEST PASS")
