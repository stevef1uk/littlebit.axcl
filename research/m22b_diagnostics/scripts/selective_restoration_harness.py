#!/usr/bin/env python3
"""Generic full-model selective-restoration harness.

The adapter is intentionally explicit so this script cannot import or modify
the running HumanEval evaluator. A later authorized adapter must implement:

    build(restored_layers: frozenset[int]) -> model
    teacher_forced_logits(model, input_ids) -> Tensor[vocab] per position

The adapter owns model loading and must preserve V1 for all non-restored MLPs.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from guards import execute_guard, output_path


def load_adapter(path: Path):
    spec = importlib.util.spec_from_file_location("m22b_adapter", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("build", "teacher_forced_logits"):
        if not hasattr(module, name):
            raise TypeError(f"adapter must define {name}()")
    return module


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--groups", nargs="+", default=["4", "5", "6", "27", "42", "47", "4-6", "38-44"])
    p.add_argument("--input", type=Path, required=True, help="fixed teacher-forced token IDs")
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    execute_guard(args, min_mem_gib=8.0)
    adapter = load_adapter(args.adapter)
    input_ids = torch.load(args.input, map_location="cpu", weights_only=True)
    teacher = adapter.build(frozenset())
    with torch.inference_mode():
        ref_logits = adapter.teacher_forced_logits(teacher, input_ids).float().cpu()
    rows = []
    for spec in args.groups:
        layers = set()
        for part in spec.split("-"):
            layers.add(int(part))
        if "-" in spec:
            a, b = sorted(layers)
            layers = set(range(a, b + 1))
        model = adapter.build(frozenset(layers))
        with torch.inference_mode():
            logits = adapter.teacher_forced_logits(model, input_ids).float().cpu()
        logp = F.log_softmax(logits, -1)
        ref_p = F.softmax(ref_logits, -1)
        kl = F.kl_div(logp, ref_p, reduction="batchmean").item()
        top_ref = ref_logits.topk(args.topk, dim=-1).indices
        top_new = logits.topk(args.topk, dim=-1).indices
        agreement = (top_ref.unsqueeze(-1) == top_new.unsqueeze(-2)).any(-1).float().mean().item()
        rows.append({"restored_layers": sorted(layers),
                     "mean_abs_logit_delta": float((logits - ref_logits).abs().mean()),
                     "max_abs_logit_delta": float((logits - ref_logits).abs().max()),
                     "kl_to_all_v1": kl, "topk_agreement": agreement})
        del model
    out = output_path("selective_restoration.json")
    out.write_text(json.dumps({"schema": "m22b_selective_restoration_v1", "rows": rows,
                               "input": str(args.input)}, indent=2))
    print(out)


if __name__ == "__main__":
    main()
