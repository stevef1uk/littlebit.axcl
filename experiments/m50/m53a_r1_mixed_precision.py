"""M53-R1 corrected baseline and fixed-mask mixed-precision benchmark."""
import argparse
import json
import time
from pathlib import Path

import torch

from m53_r1_common import (
    GROUP, dequantize, group_importance, load_weights, metrics, mixed_mask,
    mixed_quantize, quantize_g128, quantize_row, run, self_test, storage_for_masks,
    storage_uniform_g128, storage_uniform_row,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int)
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
    base = Path(f"training/activations/layer_{args.layer:02d}/real_coding_v1")
    source = base / "test.pt"
    all_x = torch.load(source, map_location="cpu", weights_only=True).float().to(device)
    fit, validation, evaluation = all_x[:1024], all_x[1024:2048], all_x[2048:4096]
    ws = load_weights(args.layer, device)
    reference = run(evaluation, ws)
    result = {
        "version": "M53-R1",
        "layer": args.layer,
        "dataset": {
            "source": str(source),
            "fit_range": [0, 1024],
            "validation_range": [1024, 2048],
            "evaluation_range": [2048, 4096],
            "fit_tokens": len(fit),
            "validation_tokens": len(validation),
            "evaluation_tokens": len(evaluation),
            "historical_reuse": True,
            "note": "All ranges reuse the historical test.pt tensor; evaluation is not an independent final test.",
        },
        "quantization": {"group": GROUP, "scale_dtype": "float16 rounded before dequantization"},
        "baselines": {},
    }
    result["baselines"]["dense_fp32"] = {"metrics": metrics(reference, reference)}
    for bits, name in ((4, "dense_int4_g128"), (3, "uniform_int3")):
        qs = [quantize_g128(w, bits) for w in ws]
        deq = [dequantize(q, s) for q, s in qs]
        result["baselines"][name] = {
            "metrics": metrics(run(evaluation, deq), reference),
            "scale_dtype": "float16",
            "storage": storage_uniform_g128(ws, bits),
        }
    row_scales = [dequantize(*quantize_row(w)) for w in ws]
    result["baselines"]["dense_int4_per_output_channel"] = {
        "metrics": metrics(run(evaluation, row_scales), reference),
        "scale_dtype": "float16",
        "storage": storage_uniform_row(ws),
    }
    scores = group_importance(fit, ws)
    masks = [mixed_mask(s, 0.40) for s in scores]
    qws = [mixed_quantize(w, m, 3) for w, m in zip(ws, masks)]
    mixed = [dequantize(q, s) for q, s in qws]
    result["mixed_int3_int4_40pct"] = {
        "metrics": metrics(run(evaluation, mixed), reference),
        "storage": storage_for_masks(ws, masks, 3),
        "total_storage_bytes": sum(e["total_bytes"] for e in storage_for_masks(ws, masks, 3)),
        "mask_policy": "activation-weighted train-range scores; fixed for compensation",
    }
    result["runtime_seconds"] = time.monotonic() - start
    result["peak_rss_mib"] = __import__("resource").getrusage(
        __import__("resource").RUSAGE_SELF
    ).ru_maxrss / 1024
    if device == "cuda":
        result["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        result["peak_cuda_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
