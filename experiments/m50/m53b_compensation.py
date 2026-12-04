"""M53B: validation-selected compensation for promising M53A candidates."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from m50d_screen import activation, metrics
from m53a_mixed_precision import load_weights, mixed, run, importance

LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


def ridge_fit(h, target, prior, ratio):
    residual = target - h @ prior.T
    if h.shape[1] > h.shape[0]:
        gram = h @ h.T
        scale = gram.diagonal().mean().clamp_min(1e-8)
        gram.diagonal().add_(ratio * scale)
        delta = torch.linalg.solve(gram, residual).T @ h
    else:
        gram = h.T @ h
        scale = gram.diagonal().mean().clamp_min(1e-8)
        gram.diagonal().add_(ratio * scale)
        delta = torch.linalg.solve(gram, h.T @ residual).T
    return (prior + delta).contiguous()


def fit_down(x, ws, ratio, block=None):
    hidden = torch.cat([F.silu(F.linear(t, ws[0])) * F.linear(t, ws[1]) for t in x.split(128)])
    target = run(x, ws)
    if block is None:
        return ridge_fit(hidden, target, ws[2], ratio)
    result = ws[2].clone()
    for start in range(0, hidden.shape[1], block):
        stop = min(start + block, hidden.shape[1])
        result[:, start:stop] = ridge_fit(hidden[:, start:stop], target, ws[2][:, start:stop], ratio)
    return result


def metric(x, ws, down, teacher):
    return metrics(run(x, ws[:2] + [down]), teacher)


def hidden(x, ws):
    return torch.cat([
        F.silu(F.linear(t, ws[0])) * F.linear(t, ws[1])
        for t in x.split(128)
    ])


def nonlinear_scale_fit(x, reference_ws, quantized_ws, ratio):
    reference = hidden(x, reference_ws)
    candidate = hidden(x, quantized_ws)
    denom = candidate.square().sum(0)
    scale = (candidate * reference).sum(0) / (
        denom + ratio * denom.mean().clamp_min(1e-8)
    )
    return scale.clamp(0.25, 4.0).contiguous()


def scaled_metric(x, ws, scale, teacher):
    values = torch.cat([
        F.linear(
            (F.silu(F.linear(t, ws[0])) * F.linear(t, ws[1])) * scale,
            ws[2],
        )
        for t in x.split(128)
    ])
    return metrics(values, teacher)


def self_test():
    torch.manual_seed(53)
    h, target, prior = torch.randn(64, 32), torch.randn(64, 16), torch.randn(16, 32)
    fitted = ridge_fit(h, target, prior, 1e-2)
    assert fitted.shape == prior.shape and torch.isfinite(fitted).all()
    print("SELF TEST PASS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int)
    parser.add_argument("--bits", type=int, choices=(2, 3))
    parser.add_argument("--mode", choices=("unstructured", "structured"))
    parser.add_argument("--fraction", type=float)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if None in (args.layer, args.bits, args.mode, args.fraction, args.output):
        parser.error("--layer, --bits, --mode, --fraction, and --output are required")
    if args.output.exists():
        raise FileExistsError(args.output)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = Path(f"training/activations/layer_{args.layer:02d}/real_coding_v1")
    train_path = base / "train.pt"
    if train_path.is_file():
        train = activation(torch.load(train_path, map_location="cpu", weights_only=True)).float().to(device)
        validation = activation(torch.load(base / "validation.pt", map_location="cpu", weights_only=True)).float().to(device)
        test = activation(torch.load(base / "test.pt", map_location="cpu", weights_only=True)).float().to(device)
        split_note = {"fit": "train", "selection": "validation"}
    elif (base / "validation.pt").is_file():
        heldout = activation(torch.load(base / "validation.pt", map_location="cpu", weights_only=True)).float().to(device)
        fit_count = max(1, int(len(heldout) * 0.75))
        train, validation = heldout[:fit_count], heldout[fit_count:]
        test = activation(torch.load(base / "test.pt", map_location="cpu", weights_only=True)).float().to(device)
        split_note = {
            "fit": "validation_prefix_fallback",
            "selection": "validation_suffix_fallback",
            "fallback_source": str(base / "validation.pt"),
        }
    else:
        heldout = activation(torch.load(base / "test.pt", map_location="cpu", weights_only=True)).float().to(device)
        fit_end = max(1, int(len(heldout) * 0.50))
        selection_end = max(fit_end + 1, int(len(heldout) * 0.75))
        train, validation, test = heldout[:fit_end], heldout[fit_end:selection_end], heldout[selection_end:]
        split_note = {
            "fit": "test_prefix_fallback",
            "selection": "test_middle_fallback",
            "evaluation": "test_suffix_fallback",
            "fallback_source": str(base / "test.pt"),
        }
    ws = load_weights(args.layer, device)
    teachers = {"train": run(train, ws), "validation": run(validation, ws), "test": run(test, ws)}
    scores = importance(train, ws, args.mode)
    quantized = [mixed(w, args.bits, args.fraction, score, args.mode)[0]
                 for w, score in zip(ws, scores)]
    trials = []
    for method, block in (("activation_aware_down", None), ("gptq_blockwise_down", 128)):
        for ratio in LAMBDAS:
            down = fit_down(train, quantized, ratio, block)
            trials.append({
                "method": method,
                "ratio": ratio,
                "validation": metric(validation, quantized, down, teachers["validation"]),
                "down": down,
            })
    for ratio in LAMBDAS:
        scale = nonlinear_scale_fit(train, ws, quantized, ratio)
        trials.append({
            "method": "nonlinear_swiglu_reconstruction",
            "ratio": ratio,
            "validation": scaled_metric(validation, quantized, scale, teachers["validation"]),
            "scale": scale,
        })
    best = min(trials, key=lambda t: t["validation"]["relative_l2"])
    if best["method"] == "nonlinear_swiglu_reconstruction":
        test_metrics = scaled_metric(test, quantized, best["scale"], teachers["test"])
    else:
        test_metrics = metric(test, quantized, best["down"], teachers["test"])
    result = {
        "layer": args.layer,
        "candidate": {"bits": args.bits, "mode": args.mode, "int4_fraction": args.fraction},
        "split": {**split_note, "evaluation": "test"},
        "baseline_test": metrics(run(test, quantized), teachers["test"]),
        "selected": {k: v for k, v in best.items() if k not in ("down", "scale")},
        "test": test_metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
