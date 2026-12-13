"""Capture M59A persistent-runtime memory and correctness baseline."""

import argparse
import atexit
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
from axengine import _axclrt

import runtime.qwen14b_hybrid_cpu as hybrid_runtime
from runtime.qwen14b_hybrid_cpu import (
    HIDDEN,
    KV_LEN,
    PREFILL,
    PROMPT,
    RESIDENT_LAYERS,
    VOCAB,
    HybridLLM,
)
from runtime.qwen14b_hybrid_persistent_kv import PersistentHybrid


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "m59a_baseline"
COMPARISON_LENGTHS = (8, 20, 39)
DECODE_STEPS = 3


def parse_proc_file(path, names):
    values = {}
    if not path.exists():
        return values
    for line in path.read_text().splitlines():
        if any(line.startswith(name + ":") for name in names):
            name, value, unit = line.split()
            values[name.rstrip(":")] = int(value) * (
                1024 if unit == "kB" else 1
            )
    return values


def process_memory():
    return {
        **parse_proc_file(
            Path("/proc/self/status"), ("VmRSS", "VmHWM")
        ),
        **parse_proc_file(
            Path("/proc/self/smaps_rollup"),
            ("Private_Clean", "Private_Dirty"),
        ),
    }


def environment_snapshot():
    keys = {
        "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
        "LD_LIBRARY_PATH", "PATH", "PYTHONPATH", "AXCL_SDK_PATH",
    }
    return {
        "cwd": os.getcwd(),
        "python_executable": os.sys.executable,
        "environment": {
            key: value for key, value in sorted(os.environ.items())
            if key in keys
        },
    }


def cache_descriptor(array, owner):
    if array is None:
        return {
            "present": False, "owner": owner, "shape": None,
            "dtype": None, "nbytes": 0,
        }
    return {
        "present": True,
        "owner": owner,
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "nbytes": int(array.nbytes),
    }


def cache_allocations(model):
    cpu_tail = []
    for layer in getattr(model, "cpu", []):
        cpu_tail.append({
            "layer": layer.layer,
            "k_cache": cache_descriptor(
                layer.k_cache, f"CPUTransformerINT4.layer_{layer.layer}"
            ),
            "v_cache": cache_descriptor(
                layer.v_cache, f"CPUTransformerINT4.layer_{layer.layer}"
            ),
        })
    device = []
    for layer, persistent in sorted(getattr(model, "npu", {}).items()):
        entry = {"layer": layer, "K_cache_bytes": None, "V_cache_bytes": None}
        try:
            persistent._context()
            _, entry["K_cache_bytes"] = persistent._input_ptr("K_cache")
            _, entry["V_cache_bytes"] = persistent._input_ptr("V_cache")
        except Exception as error:
            entry["error"] = f"{type(error).__name__}: {error}"
        device.append(entry)
    return {
        "host_k": cache_descriptor(
            getattr(model, "k", None), "HybridLLM.host"
        ),
        "host_v": cache_descriptor(
            getattr(model, "v", None), "HybridLLM.host"
        ),
        "cpu_tail": cpu_tail,
        "cpu_tail_k_bytes": sum(
            item["k_cache"]["nbytes"] for item in cpu_tail
        ),
        "cpu_tail_v_bytes": sum(
            item["v_cache"]["nbytes"] for item in cpu_tail
        ),
        "device_npu_buffers": device,
        "device_k_bytes": sum(
            item["K_cache_bytes"] or 0 for item in device
        ),
        "device_v_bytes": sum(
            item["V_cache_bytes"] or 0 for item in device
        ),
    }


def snapshot(model, stage):
    return {
        "stage": stage,
        "timestamp": time.time(),
        "process_memory_bytes": process_memory(),
        "system_memory": hybrid_runtime.system_metrics(),
        "cache_allocations": cache_allocations(model),
        "position": int(getattr(model, "position", -1)),
        "resident_npu_layers": len(getattr(model, "npu", {})),
    }


def prompt_ids(model):
    messages = [
        {"role": "system", "content": "You are a Python coding assistant."},
        {"role": "user", "content": PROMPT},
    ]
    text = model.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return np.asarray(
        model.tokenizer.encode(text, add_special_tokens=False)
    )


def make_token_ids(model, length):
    base = prompt_ids(model)
    repetitions = (length + len(base) - 1) // len(base)
    return np.tile(base, repetitions)[:length]


def comparison(model):
    ids = make_token_ids(model, max(COMPARISON_LENGTHS))
    valid_ids = np.array(sorted({
        token_id for token_id in model.tokenizer.get_vocab().values()
        if 0 <= token_id < VOCAB
    }))
    logits = []
    token_ids = []
    for length in COMPARISON_LENGTHS:
        model.reset()
        current = model.prefill(ids[:length])
        case_logits = [np.asarray(current, dtype=np.float32)]
        case_tokens = []
        for _ in range(DECODE_STEPS):
            token = int(valid_ids[np.argmax(current[valid_ids])])
            case_tokens.append(token)
            current = model.decode(token)
            case_logits.append(np.asarray(current, dtype=np.float32))
        logits.append(np.stack(case_logits))
        token_ids.append(case_tokens)
    return np.stack(logits), np.asarray(token_ids, dtype=np.int64)


def finalize(model):
    if model is not None:
        model.close()
    _axclrt._finalize_axclrt()
    atexit.unregister(_axclrt._finalize_axclrt)
    _axclrt._all_model_instances.clear()
    gc.collect()


def capture_persistent(path):
    result = {
        "experiment": "M59A persistent runtime baseline",
        "mode": "persistent",
        "configuration": {
            "model": str(hybrid_runtime.MODEL),
            "context_length": KV_LEN,
            "prefill_capacity": PREFILL,
            "resident_npu_layers": RESIDENT_LAYERS,
            "cpu_tail_layers": list(range(RESIDENT_LAYERS, 48)),
            "hidden": HIDDEN,
            "kv_dim": hybrid_runtime.KV_DIM,
            "cache_dtype": str(hybrid_runtime.BF16),
            "threads": 2,
            "prompt": PROMPT,
            "comparison_lengths": list(COMPARISON_LENGTHS),
            "comparison_decode_steps": DECODE_STEPS,
        },
        "environment": environment_snapshot(),
        "stages": [{
            "stage": "before_model_construction",
            "timestamp": time.time(),
            "process_memory_bytes": process_memory(),
            "system_memory": hybrid_runtime.system_metrics(),
        }],
    }
    model = None
    try:
        model = PersistentHybrid(threads=2)
        result["stages"].append(
            snapshot(model, "after_persistent_hybrid_construction")
        )
        model.load_npu()
        result["stages"].append(snapshot(model, "after_load_npu"))

        model.reset()
        current = model.prefill(prompt_ids(model))
        result["stages"].append(snapshot(model, "after_prefill"))
        first_token = int(
            model.valid_ids[np.argmax(current[model.valid_ids])]
        )
        model.decode(first_token)
        result["stages"].append(
            snapshot(model, "after_representative_decode")
        )

        model.reset()
        result["stages"].append(
            snapshot(model, "before_maximum_context_decode")
        )
        ids = make_token_ids(model, KV_LEN)
        model.prefill(ids[:PREFILL])
        for token in ids[PREFILL:]:
            model.decode(int(token))
        result["stages"].append(
            snapshot(model, "after_maximum_context_decode")
        )

        model.reset()
        result["stages"].append(snapshot(model, "after_reset"))
        logits, token_ids = comparison(model)
        np.savez_compressed(
            path.with_name("persistent_comparison.npz"),
            logits=logits,
            token_ids=token_ids,
            prompt_lengths=np.asarray(COMPARISON_LENGTHS),
        )
        result["comparison"] = {
            "path": str(path.with_name("persistent_comparison.npz")),
            "prompt_lengths": list(COMPARISON_LENGTHS),
            "decode_steps": DECODE_STEPS,
            "token_ids": token_ids.tolist(),
        }
    finally:
        finalize(model)
        result["stages"].append({
            "stage": "after_cleanup",
            "timestamp": time.time(),
            "process_memory": process_memory(),
            "system_memory": hybrid_runtime.system_metrics(),
        })
    path.write_text(json.dumps(result, indent=2) + "\n")


def capture_conventional(path):
    model = HybridLLM(threads=2)
    try:
        model.load_npu()
        logits, token_ids = comparison(model)
        np.savez_compressed(
            path.with_name("conventional_comparison.npz"),
            logits=logits,
            token_ids=token_ids,
            prompt_lengths=np.asarray(COMPARISON_LENGTHS),
        )
        path.write_text(json.dumps({
            "experiment": "M59A correctness comparison",
            "mode": "conventional",
            "configuration": {
                "model": str(hybrid_runtime.MODEL),
                "context_length": KV_LEN,
                "prompt": PROMPT,
                "prompt_lengths": list(COMPARISON_LENGTHS),
                "decode_steps": DECODE_STEPS,
            },
            "comparison": {
                "path": str(path.with_name("conventional_comparison.npz")),
                "prompt_lengths": list(COMPARISON_LENGTHS),
                "decode_steps": DECODE_STEPS,
                "token_ids": token_ids.tolist(),
            },
        }, indent=2) + "\n")
    finally:
        finalize(model)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("persistent", "conventional"), required=True
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / f"{args.mode}_baseline.json"
    if args.mode == "persistent":
        capture_persistent(target)
    else:
        capture_conventional(target)


if __name__ == "__main__":
    main()
