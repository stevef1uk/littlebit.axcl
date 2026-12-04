"""Memory-bounded teacher/candidate comparison without retaining full logits."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import resource
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]


def load_adapter(path: Path):
    spec = importlib.util.spec_from_file_location("m23_adapter_chunked", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def logits(model, ids, mask):
    parameter = next(parameter for parameter in model.parameters() if not parameter.is_meta)
    with torch.inference_mode():
        return model(
            ids.to(parameter.device),
            attention_mask=mask.to(parameter.device),
            use_cache=False,
        ).logits.detach().cpu()


def free_model(model):
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def add_metrics(total, values, indices):
    count = len(indices)
    total["weighted_nll"] += values["student_target_nll"] * count
    total["weighted_teacher_nll"] += values["teacher_target_nll"] * count
    total["weighted_kl"] += values["teacher_to_student_kl"] * count
    total["weighted_agreement"] += values["top1_agreement"] * count
    for local, sequence in enumerate(values["per_sequence"]):
        total["per_sequence"][indices[local]] = sequence


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct")
    parser.add_argument("--adapter", type=Path, default=ROOT / "research/m22c_energy_aware/scripts/m22d_selective_restoration_adapter.py")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    corpus = json.loads(args.corpus.read_text())
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    max_length = max(len(row["input_ids"]) for row in corpus["rows"])
    ids = torch.full((len(corpus["rows"]), max_length), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    target_mask = torch.zeros((len(corpus["rows"]), max_length - 1), dtype=torch.bool)
    for index, row in enumerate(corpus["rows"]):
        length = len(row["input_ids"])
        ids[index, :length] = torch.tensor(row["input_ids"])
        mask[index, :length] = 1
        start = max(1, row["continuation_token_start"])
        target_mask[index, start - 1:length - 1] = True

    adapter = load_adapter(args.adapter)
    configs = {
        "fully_compressed_v1": (frozenset(), frozenset()),
        "dense_int4_38_44": (
            frozenset(range(38, 45)),
            frozenset(range(38, 45)),
        ),
        "bf16_42_47": (frozenset(range(42, 48)), frozenset()),
        "dense_int4_42_47": (
            frozenset(range(42, 48)),
            frozenset(range(42, 48)),
        ),
        "dense_int4_all": (
            frozenset(range(48)),
            frozenset(range(48)),
        ),
    }
    results = {
        name: {
            "name": name,
            "restored_layers": sorted(restored),
            "dense_int4_layers": sorted(dense),
            "per_sequence": [None] * len(corpus["rows"]),
            "weighted_nll": 0.0,
            "weighted_teacher_nll": 0.0,
            "weighted_kl": 0.0,
            "weighted_agreement": 0.0,
            "token_count": 0,
            "elapsed_seconds": 0.0,
            "peak_rss_mib": 0.0,
        }
        for name, (restored, dense) in configs.items()
    }
    teacher_result = {
        "name": "original_bf16",
        "restored_layers": list(range(48)),
        "per_sequence": [None] * len(corpus["rows"]),
        "weighted_nll": 0.0,
        "token_count": 0,
        "elapsed_seconds": 0.0,
    }

    for start in range(0, len(ids), args.batch_size):
        batch_ids = ids[start:start + args.batch_size]
        batch_mask = mask[start:start + args.batch_size]
        batch_target = target_mask[start:start + args.batch_size]
        batch_indices = list(range(start, min(start + args.batch_size, len(ids))))
        teacher_start = time.monotonic()
        teacher = AutoModelForCausalLM.from_pretrained(
            args.model,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            max_memory={0: "10GiB", "cpu": "20GiB"},
            low_cpu_mem_usage=True,
            attn_implementation="eager",
        ).eval()
        teacher_logits = logits(teacher, batch_ids, batch_mask)
        free_model(teacher)
        teacher_result["elapsed_seconds"] += time.monotonic() - teacher_start
        for local, index in enumerate(batch_indices):
            labels = batch_ids[local:local + 1]
            t = torch.nn.functional.log_softmax(
                teacher_logits[local:local + 1, :-1].float(), dim=-1
            )
            target = batch_target[local:local + 1]
            nll = -t.gather(-1, labels[:, 1:].unsqueeze(-1)).squeeze(-1)[target].mean()
            teacher_result["per_sequence"][index] = {
                "index": index,
                "teacher_target_nll": float(nll),
            }
        teacher_result["weighted_nll"] += float(
            (-torch.nn.functional.log_softmax(teacher_logits[:, :-1].float(), -1)
             .gather(-1, batch_ids[:, 1:].unsqueeze(-1)).squeeze(-1)[batch_target]).mean()
        ) * len(batch_indices)
        teacher_result["token_count"] += int(batch_target.sum())

        for name, (restored, dense) in configs.items():
            candidate_start = time.monotonic()
            model = adapter.build(restored, dense_int4_layers=dense)
            candidate_logits = logits(model, batch_ids, batch_mask)
            values = adapter_metrics(candidate_logits, teacher_logits, batch_ids, batch_target)
            add_metrics(results[name], values, batch_indices)
            results[name]["token_count"] += int(batch_target.sum())
            results[name]["elapsed_seconds"] += time.monotonic() - candidate_start
            results[name]["peak_rss_mib"] = max(
                results[name]["peak_rss_mib"],
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
            )
            free_model(model)
        del teacher_logits

    teacher_nll = teacher_result["weighted_nll"] / teacher_result["token_count"]
    teacher_result["target_nll"] = teacher_nll
    for result in results.values():
        result["target_nll"] = result["weighted_nll"] / result["token_count"]
        result["teacher_target_nll"] = teacher_nll
        result["nll_degradation"] = result["target_nll"] - teacher_nll
        result["teacher_to_student_kl"] = result["weighted_kl"] / result["token_count"]
        result["top1_agreement"] = result["weighted_agreement"] / result["token_count"]
        result["fraction_of_v1_nll_degradation_recovered"] = None
        result.pop("weighted_nll")
        result.pop("weighted_teacher_nll")
        result.pop("weighted_kl")
        result.pop("weighted_agreement")
    v1 = results["fully_compressed_v1"]["nll_degradation"]
    for result in results.values():
        result["fraction_of_v1_nll_degradation_recovered"] = (
            v1 - result["nll_degradation"]
        ) / v1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "schema": "m23_chunked_pair_screen_v1",
        "corpus": str(args.corpus),
        "corpus_rows": len(ids),
        "teacher": teacher_result,
        "results": list(results.values()),
    }, indent=2))
    print(args.output)


def adapter_metrics(logits_value, teacher_logits, input_ids, target_mask):
    import torch.nn.functional as F
    labels = input_ids[:, 1:]
    student = logits_value[:, :-1].float()
    teacher = teacher_logits[:, :-1].float()
    student_logp = F.log_softmax(student, -1)
    teacher_logp = F.log_softmax(teacher, -1)
    probs = teacher_logp.exp()
    student_nll = -student_logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    teacher_nll = -teacher_logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    kl = (probs * (teacher_logp - student_logp)).sum(-1)
    agreement = student.argmax(-1).eq(teacher.argmax(-1))
    per_sequence = []
    for index in range(labels.shape[0]):
        valid = target_mask[index]
        per_sequence.append({
            "index": index,
            "student_target_nll": float(student_nll[index][valid].mean()),
            "teacher_target_nll": float(teacher_nll[index][valid].mean()),
            "nll_degradation": float(
                (student_nll[index][valid] - teacher_nll[index][valid]).mean()
            ),
            "teacher_to_student_kl": float(kl[index][valid].mean()),
            "top1_agreement": float(agreement[index][valid].float().mean()),
        })
    valid = target_mask
    return {
        "student_target_nll": float(student_nll[valid].mean()),
        "teacher_target_nll": float(teacher_nll[valid].mean()),
        "teacher_to_student_kl": float(kl[valid].mean()),
        "top1_agreement": float(agreement[valid].float().mean()),
        "per_sequence": per_sequence,
    }


if __name__ == "__main__":
    main()
