"""Small model-level teacher-forced restoration screen for M23."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import resource
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]


def load_adapter(path: Path):
    spec = importlib.util.spec_from_file_location("m23_adapter", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metrics(
    logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    input_ids: torch.Tensor,
    target_mask: torch.Tensor,
) -> dict:
    labels = input_ids[:, 1:]
    student = logits[:, :-1].float()
    teacher = teacher_logits[:, :-1].float()
    student_logp = F.log_softmax(student, dim=-1)
    teacher_logp = F.log_softmax(teacher, dim=-1)
    teacher_p = teacher_logp.exp()
    target_nll = -student_logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    teacher_nll = -teacher_logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    kl = (teacher_p * (teacher_logp - student_logp)).sum(-1)
    agreement = student.argmax(-1).eq(teacher.argmax(-1))
    mask = target_mask.to(target_nll.device)
    per_sequence = []
    for index in range(labels.shape[0]):
        per_sequence.append({
            "index": index,
            "student_target_nll": float(target_nll[index][mask[index]].mean()),
            "teacher_target_nll": float(teacher_nll[index][mask[index]].mean()),
            "nll_degradation": float(
                (target_nll[index][mask[index]] - teacher_nll[index][mask[index]]).mean()
            ),
            "teacher_to_student_kl": float(kl[index][mask[index]].mean()),
            "top1_agreement": float(agreement[index][mask[index]].float().mean()),
        })
    teacher_nll_mean = teacher_nll[mask].mean()
    student_nll_mean = target_nll[mask].mean()
    return {
        "student_target_nll": float(student_nll_mean),
        "teacher_target_nll": float(teacher_nll_mean),
        "nll_degradation": float(student_nll_mean - teacher_nll_mean),
        "teacher_to_student_kl": float(kl.mean()),
        "top1_agreement": float(agreement.float().mean()),
        "per_sequence": per_sequence,
    }


def model_logits(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    batch_size: int = 4,
) -> torch.Tensor:
    parameter = next(parameter for parameter in model.parameters() if not parameter.is_meta)
    outputs = []
    with torch.inference_mode():
        for start in range(0, input_ids.shape[0], batch_size):
            output = model(
                input_ids[start:start + batch_size].to(parameter.device),
                attention_mask=attention_mask[start:start + batch_size].to(parameter.device),
                use_cache=False,
            ).logits.detach().cpu()
            outputs.append(output)
    return torch.cat(outputs, dim=0)


def rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=ROOT / "research/m22c_energy_aware/results/teacher_forcing_corpus_v3.json")
    parser.add_argument("--output", type=Path, default=ROOT / "research/m22c_energy_aware/results/m23_initial_screen.json")
    parser.add_argument("--adapter", type=Path, default=ROOT / "research/m22c_energy_aware/scripts/m22d_selective_restoration_adapter.py")
    parser.add_argument("--model", type=Path, default=ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct")
    parser.add_argument("--teacher-logits", type=Path)
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--teacher-only", action="store_true")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    corpus = json.loads(args.corpus.read_text())
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    max_length = max(len(row["input_ids"]) for row in corpus["rows"])
    input_ids = torch.full(
        (len(corpus["rows"]), max_length), pad_id, dtype=torch.long
    )
    attention_mask = torch.zeros_like(input_ids)
    target_mask = torch.zeros(
        (len(corpus["rows"]), max_length - 1), dtype=torch.bool
    )
    for index, row in enumerate(corpus["rows"]):
        length = len(row["input_ids"])
        input_ids[index, :length] = torch.tensor(row["input_ids"], dtype=torch.long)
        attention_mask[index, :length] = 1
        start = max(1, row["continuation_token_start"])
        end = min(length, row["sequence_token_count"])
        target_mask[index, start - 1:end - 1] = True
    adapter = load_adapter(args.adapter)
    results = []

    if args.teacher_logits:
        teacher_logits = torch.load(args.teacher_logits, weights_only=True).float()
    else:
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
        teacher_logits = model_logits(teacher, input_ids, attention_mask)
        teacher_logits_repeat = model_logits(teacher, input_ids, attention_mask)
        teacher_consistency = (teacher_logits_repeat - teacher_logits).abs()
        teacher_metrics = metrics(teacher_logits, teacher_logits, input_ids, target_mask)
        results.append({
            "name": "original_bf16",
            "restored_layers": list(range(48)),
            "elapsed_seconds": time.monotonic() - teacher_start,
            "teacher_self_max_abs_logit_delta": float(teacher_consistency.max()),
            "teacher_self_mean_abs_logit_delta": float(teacher_consistency.mean()),
            **teacher_metrics,
        })
        torch.save(teacher_logits.half(), args.output.with_name("m23_teacher_logits.float16.pt"))
        del teacher, teacher_logits_repeat
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if args.teacher_only:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps({
                "schema": "m23_teacher_consistency_v1",
                "elapsed_seconds": time.monotonic() - teacher_start,
                "teacher_self_max_abs_logit_delta": float(teacher_consistency.max()),
                "teacher_self_mean_abs_logit_delta": float(teacher_consistency.mean()),
                **teacher_metrics,
            }, indent=2))
            print(args.output)
            return
    teacher_logits = teacher_logits.float()
    groups = {
        "fully_compressed_v1": frozenset(),
        "restored_42": frozenset({42}),
        "restored_38_44": frozenset(range(38, 45)),
        "restored_4_5": frozenset({4, 5}),
        "dense_int4_38_44": frozenset(range(38, 45)),
        **{
            f"restored_{start}_{start + 5}": frozenset(range(start, start + 6))
            for start in range(0, 48, 6)
        },
        "restored_36_47": frozenset(range(36, 48)),
        "restored_42_47": frozenset(range(42, 48)),
        "bf16_42_47": frozenset(range(42, 48)),
        "dense_int4_42_47": frozenset(range(42, 48)),
        "dense_int4_all": frozenset(range(48)),
        "dense_int4_36_47": frozenset(range(36, 48)),
        "dense_int4_12_23_36_47": (
            frozenset(range(12, 24)) | frozenset(range(36, 48))
        ),
        "dense_int4_12_47": frozenset(range(12, 48)),
    }
    selected_groups = args.groups or list(groups)
    for name in selected_groups:
        restored = groups[name]
        start = time.monotonic()
        dense = restored if name.startswith("dense_int4_") else frozenset()
        model = adapter.build(restored, dense_int4_layers=dense)
        logits = model_logits(model, input_ids, attention_mask)
        row = metrics(logits, teacher_logits, input_ids, target_mask)
        row.update({
            "name": name,
            "restored_layers": sorted(restored),
            "elapsed_seconds": time.monotonic() - start,
            "peak_rss_mib": rss_mib(),
            "peak_vram_allocated_mib": (
                torch.cuda.max_memory_allocated() / 2**20
                if torch.cuda.is_available() else None
            ),
        })
        results.append(row)
        del model, logits
        gc.collect()
        torch.cuda.empty_cache()

    v1 = next((row for row in results if row["name"] == "fully_compressed_v1"), None)
    if v1:
        for row in results:
            denominator = v1["nll_degradation"]
            row["fraction_of_v1_nll_degradation_recovered"] = (
                None if abs(denominator) < 1e-12
                else (denominator - row["nll_degradation"]) / denominator
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "schema": "m23_initial_teacher_forced_screen_v1",
        "corpus": str(args.corpus),
        "corpus_rows": len(corpus["rows"]),
        "results": results,
        "peak_rss_mib": rss_mib(),
    }, indent=2))
    print(args.output)


if __name__ == "__main__":
    main()
