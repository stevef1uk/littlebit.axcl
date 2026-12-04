"""M53A: activation-aware mixed INT2/INT3/INT4 MLP screening.

Calibration scores use train activations and all reported errors use the
held-out test split. Storage includes packed payload, FP16 scales, masks,
indices, headers, and 64-byte alignment.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from m50d_screen import activation, metrics

ROOT = Path("checkpoints/Qwen2.5-Coder-14B-Instruct")
GROUP = 128
ALIGN = 64
FRACTIONS = (0.05, 0.10, 0.20, 0.30, 0.40)


def quantize(w, bits, unit="g128"):
    if unit == "g128":
        assert w.shape[1] % GROUP == 0
        view = w.reshape(w.shape[0], -1, GROUP)
    elif unit == "row":
        view = w.reshape(w.shape[0], 1, w.shape[1])
    else:
        raise ValueError(unit)
    limit = 2 ** (bits - 1) - 1
    scale = (view.abs().amax(-1, keepdim=True) / limit).clamp_min(1e-8)
    return ((view / scale).round().clamp(-limit, limit) * scale).reshape_as(w)


def align(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def storage(shape, bits, selected, mode):
    rows, cols = shape
    groups = math.ceil(cols / GROUP)
    units = rows * groups if mode == "unstructured" else rows
    if mode == "unstructured":
        payload_bits = ((units - selected) * GROUP * bits
                        + selected * GROUP * 4)
        scale_units = units
    else:
        payload_bits = ((units - selected) * groups * GROUP * bits
                        + selected * groups * GROUP * 4)
        scale_units = units * groups
    payload = align((payload_bits + 7) // 8)
    scales = align(scale_units * 2)
    mask = align(math.ceil(units / 8))
    indices = align(selected * 4)
    return {
        "payload_bytes": payload,
        "scale_bytes": scales,
        "mask_bytes": mask,
        "index_bytes": indices,
        "header_bytes": ALIGN,
        "total_bytes": payload + scales + mask + indices + ALIGN,
        "units": units,
        "selected_units": selected,
    }


def importance(x, ws, mode):
    gate_input = x.square().mean(0)
    hidden = torch.cat([
        F.silu(F.linear(t, ws[0])) * F.linear(t, ws[1])
        for t in x.split(128)
    ])
    activations = (gate_input, gate_input, hidden.square().mean(0))
    scores = []
    for w, act in zip(ws, activations):
        weighted = w.square() * act.unsqueeze(0)
        if mode == "unstructured":
            scores.append(weighted.reshape(w.shape[0], -1, GROUP).sum(-1))
        else:
            scores.append(weighted.sum(1))
    return scores


def mixed(w, bits, fraction, score, mode):
    units = score.numel()
    keep = max(1, min(units, round(units * fraction)))
    ids = score.reshape(-1).argsort(descending=True, stable=True)[:keep]
    low = quantize(w, bits)
    high = quantize(w, 4)
    if mode == "unstructured":
        low = low.reshape(-1, GROUP)
        high = high.reshape(-1, GROUP)
        low[ids] = high[ids]
        out = low.reshape_as(w)
    elif mode == "structured":
        low[ids] = high[ids]
        out = low
    else:
        raise ValueError(mode)
    return out, storage(tuple(w.shape), bits, keep, mode)


def mlp(x, ws):
    return F.linear(F.silu(F.linear(x, ws[0])) * F.linear(x, ws[1]), ws[2])


def run(x, ws):
    return torch.cat([mlp(t, ws) for t in x.split(128)])


def load_weights(layer, device):
    index = json.loads((ROOT / "model.safetensors.index.json").read_text())["weight_map"]
    result = []
    for branch in ("gate", "up", "down"):
        name = f"model.layers.{layer}.mlp.{branch}_proj.weight"
        with safe_open(ROOT / index[name], framework="pt", device="cpu") as f:
            result.append(f.get_tensor(name).to(device=device, dtype=torch.float32))
    return result


def self_test():
    torch.manual_seed(53)
    w, x = torch.randn(256, 256), torch.randn(32, 256)
    ws = [w, torch.randn_like(w), torch.randn(256, 256)]
    for mode, fraction in (("unstructured", 0.2), ("structured", 0.4)):
        scores = importance(x, ws, mode)[0]
        z, info = mixed(w, 3, fraction, scores, mode)
        assert z.shape == w.shape and torch.isfinite(z).all()
        assert info["selected_units"] == round(info["units"] * fraction)
        assert info["total_bytes"] >= info["payload_bytes"]
    print("SELF TEST PASS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", nargs="+", type=int, default=[4, 6, 27, 42])
    parser.add_argument("--output", type=Path, default=Path("experiments/m50/m53a.json"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for layer in args.layers:
        start = time.monotonic()
        base = Path(f"training/activations/layer_{layer:02d}/real_coding_v1")
        score_path = base / "train.pt"
        score_name = "train"
        if score_path.is_file():
            train = activation(torch.load(score_path, map_location="cpu", weights_only=True)).float().to(device)
            test = activation(torch.load(base / "test.pt", map_location="cpu", weights_only=True)).float().to(device)
        elif (base / "validation.pt").is_file():
            train = activation(torch.load(base / "validation.pt", map_location="cpu", weights_only=True)).float().to(device)
            test = activation(torch.load(base / "test.pt", map_location="cpu", weights_only=True)).float().to(device)
            score_name = "validation_fallback"
        else:
            heldout = activation(torch.load(base / "test.pt", map_location="cpu", weights_only=True)).float().to(device)
            midpoint = len(heldout) // 2
            train, test = heldout[:midpoint], heldout[midpoint:]
            score_name = "test_prefix_fallback"
        ws = load_weights(layer, device)
        ref = run(test, ws)
        row = {
            "layer": layer,
            "split": {"scoring": score_name, "evaluation": "test"},
            "tokens": {score_name: len(train), "test": len(test)},
            "baselines": {},
            "configs": [],
        }
        row["baselines"]["dense_fp32"] = {"storage_bytes": sum(w.numel() * 4 for w in ws)}
        row["baselines"]["dense_int4_g128"] = {
            "metrics": metrics(run(test, [quantize(w, 4) for w in ws]), ref),
            "storage_bytes": sum(storage(tuple(w.shape), 4, 0, "unstructured")["total_bytes"] for w in ws),
        }
        row["baselines"]["dense_int4_per_output_channel"] = {
            "metrics": metrics(run(test, [quantize(w, 4, "row") for w in ws]), ref),
            "storage_bytes": sum(align(w.numel() // 2) + align(w.shape[0] * 2) + ALIGN for w in ws),
        }
        for bits in (2, 3):
            row["baselines"][f"dense_int{bits}_g128"] = {
                "metrics": metrics(run(test, [quantize(w, bits) for w in ws]), ref),
                "storage_bytes": sum(storage(tuple(w.shape), bits, 0, "unstructured")["total_bytes"] for w in ws),
            }
        for mode in ("unstructured", "structured"):
            scores = importance(train, ws, mode)
            for bits in (2, 3):
                for fraction in FRACTIONS:
                    mixed_ws, accounting = zip(*(mixed(w, bits, fraction, score, mode)
                                                  for w, score in zip(ws, scores)))
                    row["configs"].append({
                        "bits": bits,
                        "mode": mode,
                        "int4_fraction": fraction,
                        "metrics": metrics(run(test, list(mixed_ws)), ref),
                        "storage": list(accounting),
                        "total_storage_bytes": sum(s["total_bytes"] for s in accounting),
                    })
        rows.append(row)
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, indent=2, allow_nan=False))
        tmp.replace(args.output)
        del train, test, ws, ref
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"layer {layer} complete in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
