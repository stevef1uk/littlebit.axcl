"""Guarded teacher-forced selective-restoration evaluation."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from guards import fresh_output, guard

ROOT = Path(__file__).resolve().parents[3]


def load_adapter(path: Path):
    spec = importlib.util.spec_from_file_location("m22d_adapter", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate(logits: torch.Tensor, input_ids: torch.Tensor, eos_id: int, topk: int) -> dict:
    shifted_logits = logits[:, :-1].float()
    labels = input_ids[:, 1:].to(logits.device)
    logp = F.log_softmax(shifted_logits, dim=-1)
    ce = F.nll_loss(logp.reshape(-1, logp.shape[-1]), labels.reshape(-1)).item()
    top = shifted_logits.topk(topk, dim=-1).indices
    return {
        "cross_entropy": ce,
        "eos_probability_mean": float(logp.exp()[..., eos_id].mean()),
        "top1_eos_rate": float((top[..., 0] == eos_id).float().mean()),
        "topk_count": topk,
        "logits": logits.detach().cpu(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--adapter", type=Path,
                        default=Path(__file__).with_name("m22d_selective_restoration_adapter.py"))
    parser.add_argument("--tokenizer", type=Path,
                        default=ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct")
    parser.add_argument("--corpus", type=Path,
                        default=ROOT / "research/m22c_energy_aware/results/teacher_forcing_corpus_v3.json")
    parser.add_argument("--groups", nargs="+", default=["none", "5", "6", "42", "5,6,42", "38-44"])
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--include-original", action="store_true")
    args = parser.parse_args()
    guard(args, min_mem_gib=8.0)
    adapter = load_adapter(args.adapter)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    corpus = json.loads(args.corpus.read_text())
    input_ids = torch.tensor([row["input_ids"] for row in corpus["rows"]], dtype=torch.long)
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise SystemExit("tokenizer has no EOS token")
    results = []

    def run_model(name: str, model):
        uncached = adapter.teacher_forced_logits(model, input_ids).float().cpu()
        cached = model(input_ids.to(next(model.parameters()).device),
                       use_cache=True).logits.float().cpu()
        base = evaluate(uncached, input_ids, eos_id, args.topk)
        cached_delta = (cached - uncached).abs()
        base.pop("logits")
        base.update({
            "name": name,
            "cached_uncached_max_abs_logit_delta": float(cached_delta.max()),
            "cached_uncached_mean_abs_logit_delta": float(cached_delta.mean()),
        })
        return base, uncached

    reference_model = adapter.build(frozenset())
    reference, reference_logits = run_model("fully_compressed_v1", reference_model)
    results.append(reference)
    del reference_model
    for spec in args.groups:
        restored = frozenset() if spec == "none" else adapter.parse_layer_spec(spec)
        model = adapter.build(restored)
        row, logits = run_model(f"restored_{spec}", model)
        row.update({
            "restored_layers": sorted(restored),
            "kl_to_fully_compressed": float(F.kl_div(
                F.log_softmax(logits[:, 1:].float(), -1),
                F.softmax(reference_logits[:, 1:].float(), -1),
                reduction="batchmean",
            )),
            "top1_agreement": float((
                logits[:, 1:].argmax(-1) == reference_logits[:, 1:].argmax(-1)
            ).float().mean()),
        })
        results.append(row)
        del model
    if args.include_original:
        model = adapter.build_original()
        row, _ = run_model("original_bf16", model)
        results.append(row)
        del model
    out = fresh_output("selective_restoration_eval.json")
    out.write_text(json.dumps({"schema": "m22d_selective_restoration_eval_v1",
                               "results": results}, indent=2))
    print(out)


if __name__ == "__main__":
    main()
