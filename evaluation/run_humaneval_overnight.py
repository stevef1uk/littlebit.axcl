import os
import gc
import sys
import gzip
import json
import time
import random
import hashlib
import fcntl
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = Path("/workspace")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))

MODEL = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"
DATA = ROOT / "evaluation/datasets/HumanEval.jsonl.gz"
OUT = ROOT / "evaluation/results/humaneval_v1"
OUT.mkdir(parents=True, exist_ok=True)

lock = open(OUT / "run.lock", "a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

N = 50
BATCH = 10
MAX_NEW = 256
SEED = 2029
HOURS = 7

torch.manual_seed(SEED)
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_num_threads(8)

data = DATA.read_bytes()
digest = hashlib.sha256(data).hexdigest()

assert digest == (
    "b796127e635a67f93fb35c04f4cb03cf06"
    "f38c8072ee7cee8833d7bee06979ef"
)

problems = [
    json.loads(line)
    for line in gzip.decompress(data).splitlines()
]

assert len(problems) == 164

problems.sort(key=lambda p: p["task_id"])
selected = random.Random(SEED).sample(problems, N)

settings = {
    "dataset_sha256": digest,
    "seed": SEED,
    "task_ids": [p["task_id"] for p in selected],
    "max_new_tokens": MAX_NEW,
    "do_sample": False,
    "prompt_format": "raw_humaneval_completion",
    "torch_version": torch.__version__,
    "tf32": False,
}

settings_path = OUT / "settings.json"

if settings_path.exists():
    assert json.loads(settings_path.read_text()) == settings
else:
    settings_path.write_text(json.dumps(settings, indent=2))

tokenizer = AutoTokenizer.from_pretrained(
    MODEL, local_files_only=True
)

deadline = time.monotonic() + HOURS * 3600


def load_baseline():
    print("\nLoading original BF16 model...", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "8GiB", "cpu": "23GiB"},
        attn_implementation="eager",
        low_cpu_mem_usage=True,
    )

    return model.eval()


def load_compressed():
    print("\nLoading fully compressed model...", flush=True)

    # Reuse the successfully tested model-loading code.
    path = ROOT / "evaluation/test_14b_fully_compressed.py"
    source = path.read_text()

    marker = 'print("Running full-model smoke test...", flush=True)'
    assert source.count(marker) == 1

    source = source.split(marker)[0]

    guard = "assert not RESULTS.exists(), RESULTS"
    assert source.count(guard) == 1

    # Do not touch the previous five-prompt results.
    source = source.replace(guard, "")

    namespace = {
        "__name__": "humaneval_compressed_loader",
        "__file__": str(path),
    }

    exec(compile(source, str(path), "exec"), namespace)

    model = namespace["model"]
    return model.eval()


def completed(path):
    if not path.exists():
        return set()

    rows = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

    ids = [row["task_id"] for row in rows]
    assert len(ids) == len(set(ids)), path
    return set(ids)


def append_result(path, result):
    with path.open("a") as f:
        f.write(json.dumps(result) + "\n")
        f.flush()
        os.fsync(f.fileno())


def run_batch(kind, batch):
    path = OUT / f"{kind}.jsonl"
    done = completed(path)

    pending = [
        p for p in batch
        if p["task_id"] not in done
    ]

    if not pending:
        return True

    if time.monotonic() >= deadline:
        return False

    model = (
        load_baseline()
        if kind == "bf16"
        else load_compressed()
    )

    device = model.get_input_embeddings().weight.device

    try:
        for problem in pending:
            if time.monotonic() >= deadline:
                return False

            task_id = problem["task_id"]

            print(
                f"\n=== {kind} | {task_id} | "
                f"{len(done)+1}/{N} ===",
                flush=True
            )

            inputs = tokenizer(
                problem["prompt"],
                return_tensors="pt",
                add_special_tokens=False
            ).to(device)

            torch.cuda.synchronize()
            start = time.perf_counter()

            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.eos_token_id,
                )

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start

            generated = output[
                0, inputs["input_ids"].shape[1]:
            ]

            completion = tokenizer.decode(
                generated,
                skip_special_tokens=True
            )

            count = len(generated)

            result = {
                "task_id": task_id,
                "completion": completion,
                "generated_token_ids": generated.cpu().tolist(),
                "generated_tokens": count,
                "seconds": elapsed,
                "tokens_per_second": count / elapsed,
            }

            append_result(path, result)
            done.add(task_id)

            print(completion, flush=True)
            print(
                f"Saved {kind}: {len(done)}/{N} | "
                f"{count} tokens | "
                f"{elapsed:.1f}s | "
                f"{count/elapsed:.3f} tok/s",
                flush=True
            )

            del output, generated, inputs

    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()

    return True


print("HUMANEVAL OVERNIGHT BENCHMARK", flush=True)
print("Problems per model:", N, flush=True)
print("Time budget hours:", HOURS, flush=True)
print("Dataset SHA256:", digest, flush=True)
print("Results directory:", OUT, flush=True)

for offset in range(0, N, BATCH):
    batch = selected[offset:offset+BATCH]

    print(
        f"\n=== BATCH {offset//BATCH+1} ===",
        flush=True
    )

    if not run_batch("bf16", batch):
        break

    if not run_batch("littlebit_v1", batch):
        break

a = completed(OUT / "bf16.jsonl")
b = completed(OUT / "littlebit_v1.jsonl")

print("\n=== BENCHMARK SUMMARY ===", flush=True)
print("BF16 completed:", len(a), flush=True)
print("LittleBit V1 completed:", len(b), flush=True)
print("Matched problems:", len(a & b), flush=True)

if len(a) == N and len(b) == N:
    print("HUMANEVAL GENERATION COMPLETE", flush=True)
else:
    print("PARTIAL RESULTS SAVED — RESUME AVAILABLE", flush=True)

print("Functional scoring is a separate step.", flush=True)
