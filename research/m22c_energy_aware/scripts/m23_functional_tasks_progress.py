"""Progress-aware M23 coding-task screen for future isolated runs."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[3]
SOURCE = Path(__file__).with_name("m23_functional_tasks.py")
MODEL = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"


def source_module():
    spec = importlib.util.spec_from_file_location("m23_functional_tasks", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {SOURCE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def atomic_write(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2))
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configuration", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    args = parser.parse_args()

    source = source_module()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    adapter = source.adapter_module()
    start = time.monotonic()
    if args.configuration == "original_bf16":
        model = adapter.build_original()
    elif args.configuration == "fully_compressed_v1":
        model = adapter.build(frozenset())
    else:
        groups = {
            "int4_42_47": frozenset(range(42, 48)),
            "int4_12_23_36_47": frozenset(range(12, 24)) | frozenset(range(36, 48)),
            "int4_12_47": frozenset(range(12, 48)),
            "int4_all": frozenset(range(48)),
        }
        restored = groups[args.configuration]
        model = adapter.build(restored, dense_int4_layers=restored)
    model.eval()
    parameter = next(parameter for parameter in model.parameters() if not parameter.is_meta)
    rows = []

    def snapshot() -> dict:
        return {
            "schema": "m23_functional_coding_tasks_progress_v1",
            "configuration": args.configuration,
            "elapsed_seconds": time.monotonic() - start,
            "max_new_tokens": args.max_new_tokens,
            "completed_tasks": len(rows),
            "total_tasks": len(source.TASKS),
            "results": rows,
        }

    with torch.inference_mode():
        for task_number, (name, (prompt, symbol, tests)) in enumerate(
            source.TASKS.items(), start=1
        ):
            messages = [
                {"role": "system", "content": "You are a Python coding assistant."},
                {"role": "user", "content": prompt},
            ]
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(rendered, return_tensors="pt")
            ids = inputs.input_ids.to(parameter.device)
            mask = inputs.attention_mask.to(parameter.device)
            task_start = time.monotonic()
            generated = model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
            generated_tokens = int(generated.shape[1] - ids.shape[1])
            elapsed = time.monotonic() - task_start
            text = tokenizer.decode(
                generated[0, ids.shape[1]:].detach().cpu(),
                skip_special_tokens=True,
            )
            code = source.extract(text)
            rows.append({
                "task": name,
                "raw_generation": text,
                "extracted_code": code,
                "score": source.score(code, symbol, tests),
                "elapsed_seconds": elapsed,
                "generated_tokens": generated_tokens,
                "tokens_per_second": (
                    generated_tokens / elapsed if elapsed > 0 else None
                ),
            })
            atomic_write(args.output.with_suffix(args.output.suffix + ".partial"), snapshot())
            print(
                f"[{args.configuration}] task {task_number}/{len(source.TASKS)} "
                f"{name}: {generated_tokens} tokens in {elapsed:.2f}s",
                flush=True,
            )

    final = snapshot()
    final["peak_rss_mib"] = __import__("resource").getrusage(
        __import__("resource").RUSAGE_SELF
    ).ru_maxrss / 1024.0
    final["peak_vram_allocated_mib"] = (
        torch.cuda.max_memory_allocated() / 2**20
        if torch.cuda.is_available() else None
    )
    atomic_write(args.output, final)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
