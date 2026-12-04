"""M53-R1 corrected compensation benchmark.

Teacher outputs are always computed from original weights. Ordinary
blockwise regression is intentionally absent and is not called GPTQ.
"""
import argparse
import json
import resource
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from m53_r1_common import (
    dequantize, group_importance, hidden, load_weights, metrics, mixed_mask,
    mixed_quantize, quantize_g128, quantize_row, run, self_test, storage_for_masks,
    storage_uniform_g128, storage_uniform_row,
)

LAMBDAS = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0)


def ridge_fit(hidden_q, teacher_output, prior, ratio):
    residual = teacher_output - hidden_q @ prior.T
    gram = hidden_q @ hidden_q.T
    gram.diagonal().add_(ratio * gram.diagonal().mean().clamp_min(1e-8))
    return (prior + torch.linalg.solve(gram, residual).T @ hidden_q).contiguous()


def scaled_output(x, ws, alpha):
    return torch.cat([
        F.linear((F.silu(F.linear(t, ws[0])) * F.linear(t, ws[1])) * alpha, ws[2])
        for t in x.split(128)
    ])


def nonlinear_alpha(teacher_hidden, quant_hidden, ratio):
    denominator = quant_hidden.square().sum(0)
    alpha = (quant_hidden * teacher_hidden).sum(0) / (
        denominator + ratio * denominator.mean().clamp_min(1e-8)
    )
    return alpha.clamp(0.25, 4.0)


def choose(trials):
    return min(trials, key=lambda x: x["validation"]["relative_l2"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int)
    parser.add_argument("--bits", type=int, choices=(3,), default=3)
    parser.add_argument("--fraction", type=float, default=0.40)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.layer is None or args.output is None:
        parser.error("--layer and --output are required")
    if args.output.exists():
        raise FileExistsError(args.output)
    start = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = Path(f"training/activations/layer_{args.layer:02d}/real_coding_v1/test.pt")
    all_x = torch.load(source, map_location="cpu", weights_only=True).float().to(device)
    fit, validation, evaluation = all_x[:1024], all_x[1024:2048], all_x[2048:4096]
    ws = load_weights(args.layer, device)
    teacher_fit = run(fit, ws)
    teacher_validation = run(validation, ws)
    teacher_evaluation = run(evaluation, ws)
    scores = group_importance(fit, ws)
    masks = [mixed_mask(s, args.fraction) for s in scores]
    qws = [mixed_quantize(w, m, args.bits) for w, m in zip(ws, masks)]
    mixed_ws = [dequantize(q, s) for q, s in qws]
    hidden_fit = hidden(fit, mixed_ws)
    hidden_validation = hidden(validation, mixed_ws)
    hidden_evaluation = hidden(evaluation, mixed_ws)
    base = metrics(run(evaluation, mixed_ws), teacher_evaluation)
    trials = [{
        "method": "uncompensated_mixed",
        "ratio": None,
        "validation": metrics(run(validation, mixed_ws), teacher_validation),
        "deployable": True,
    }]
    best_deployable = None
    best_score = float("inf")
    fp32_trials = []
    for ratio in LAMBDAS:
        candidate = ridge_fit(hidden_fit, teacher_fit, mixed_ws[2], ratio)
        candidate_q = mixed_quantize(candidate, masks[2], args.bits)
        candidate_deploy = dequantize(*candidate_q)
        validation_metrics = metrics(F.linear(hidden_validation, candidate_deploy), teacher_validation)
        trials.append({
            "method": "regularised_down",
            "ratio": ratio,
            "validation": validation_metrics,
            "deployable": True,
        })
        if validation_metrics["relative_l2"] < best_score:
            best_score = validation_metrics["relative_l2"]
            best_deployable = candidate_deploy.clone()
        fp32_metrics = metrics(F.linear(hidden_evaluation, candidate), teacher_evaluation)
        fp32_trials.append({"ratio": ratio, "evaluation": fp32_metrics})
        del candidate, candidate_q, candidate_deploy
    # Existing nonlinear intermediate-channel scaling, unfurled and folded.
    teacher_hidden_fit = hidden(fit, ws)
    for ratio in LAMBDAS:
        alpha = nonlinear_alpha(teacher_hidden_fit, hidden_fit, ratio)
        val_unfurled = metrics(scaled_output(validation, mixed_ws, alpha), teacher_validation)
        trials.append({
            "method": "nonlinear_scale_unfurled",
            "ratio": ratio,
            "validation": val_unfurled,
            "alpha_storage_bytes": alpha.numel() * 4,
            "extra_compute": "one elementwise multiply per intermediate activation",
            "deployable": False,
        })
        q_up = mixed_quantize(ws[1] * alpha[:, None], masks[1], args.bits)
        folded_up = [mixed_ws[0], dequantize(*q_up), mixed_ws[2]]
        trials.append({
            "method": "nonlinear_scale_folded_up_requantized",
            "ratio": ratio,
            "validation": metrics(run(validation, folded_up), teacher_validation),
            "alpha_storage_bytes": 0,
            "extra_compute": "none beyond mixed projection",
            "deployable": True,
        })
        q_down = mixed_quantize(ws[2] * alpha[None, :], masks[2], args.bits)
        folded_down = [mixed_ws[0], mixed_ws[1], dequantize(*q_down)]
        trials.append({
            "method": "nonlinear_scale_folded_down_requantized",
            "ratio": ratio,
            "validation": metrics(run(validation, folded_down), teacher_validation),
            "alpha_storage_bytes": 0,
            "extra_compute": "none beyond mixed projection",
            "deployable": True,
        })
        del alpha, q_up, q_down, folded_up, folded_down
    selected = choose([t for t in trials if t["deployable"]])
    if selected["method"] == "regularised_down":
        selected_eval = metrics(F.linear(hidden_evaluation, best_deployable), teacher_evaluation)
        selected_storage = storage_for_masks(ws, masks, args.bits)
    elif selected["method"] == "uncompensated_mixed":
        selected_eval = base
        selected_storage = storage_for_masks(ws, masks, args.bits)
    else:
        alpha = nonlinear_alpha(teacher_hidden_fit, hidden_fit, selected["ratio"])
        if selected["method"] == "nonlinear_scale_folded_up_requantized":
            q_up = mixed_quantize(ws[1] * alpha[:, None], masks[1], args.bits)
            selected_eval = metrics(
                run(evaluation, [mixed_ws[0], dequantize(*q_up), mixed_ws[2]]),
                teacher_evaluation,
            )
        else:
            q_down = mixed_quantize(ws[2] * alpha[None, :], masks[2], args.bits)
            selected_eval = metrics(
                run(evaluation, [mixed_ws[0], mixed_ws[1], dequantize(*q_down)]),
                teacher_evaluation,
            )
        del alpha
        selected_storage = storage_for_masks(ws, masks, args.bits)
    result = {
        "version": "M53-R1",
        "layer": args.layer,
        "candidate": {"bits": args.bits, "int4_fraction": args.fraction, "allocation": "G128"},
        "dataset": {
            "source": str(source),
            "fit_range": [0, 1024],
            "validation_range": [1024, 2048],
            "evaluation_range": [2048, 4096],
            "fit_tokens": len(fit),
            "validation_tokens": len(validation),
            "evaluation_tokens": len(evaluation),
            "historical_reuse": True,
            "note": "Reuses historical test.pt; evaluation is disjoint but not an independent final test.",
        },
        "baselines": {
            "dense_int4_g128": {
                "metrics": metrics(run(evaluation, [dequantize(*quantize_g128(w, 4)) for w in ws]), teacher_evaluation),
                "storage": storage_uniform_g128(ws, 4),
            },
            "dense_int4_per_output_channel": {
                "metrics": metrics(run(evaluation, [
                dequantize(*quantize_row(w)) for w in ws
                ]), teacher_evaluation),
                "storage": storage_uniform_row(ws),
            },
            "uniform_int3": {
                "metrics": metrics(run(evaluation, [dequantize(*quantize_g128(w, 3)) for w in ws]), teacher_evaluation),
                "storage": storage_uniform_g128(ws, 3),
            },
            "uncompensated_mixed": {
                "metrics": base,
                "storage": storage_for_masks(ws, masks, args.bits),
            },
        },
        "selection": {
            "all_validation_trials": trials,
            "selected_deployable": selected,
            "selected_evaluation": selected_eval,
            "storage": selected_storage,
        },
        "fp32_unconstrained_diagnostic": {
            "trials": fp32_trials,
            "note": "Not deployable; compensated down matrices are not requantized.",
        },
        "runtime_seconds": time.monotonic() - start,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    if device == "cuda":
        result["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        result["peak_cuda_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
