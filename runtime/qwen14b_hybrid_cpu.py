import argparse
import atexit
import gc
import json
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

import axengine as axe
import ml_dtypes
import numpy as np
from axengine import _axclrt
from transformers import AutoTokenizer

from runtime.cpu_head_int4 import CPUHeadINT4
from runtime.cpu_transformer_int4 import CPUTransformerINT4


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/qwen_coder_14b_s4_ctx1024"
RESULTS = ROOT / "benchmarks"
LAYERS = 48
RESIDENT_LAYERS = 42
HIDDEN = 5120
VOCAB = 152064
KV_DIM = 1024
KV_LEN = 1023
PREFILL = 128
BF16 = ml_dtypes.bfloat16
PROVIDERS = ["AXCLRTExecutionProvider"]
PROMPT = "Write a Python function add_numbers(a, b) that returns their sum. Output only code."
CODING_PROMPTS = [
    PROMPT,
    (
        "Write a Python function binary_search(arr, target) that returns the "
        "index of target or -1. Output only code."
    ),
    (
        "Write a Python function is_palindrome(s) that returns True when s "
        "is a palindrome, ignoring case and non-alphanumeric characters. "
        "Output only code."
    ),
    (
        "Fix this Python factorial function so it handles zero and rejects "
        "negative inputs: def factorial(n): return n * factorial(n - 1). "
        "Output only code."
    ),
    (
        "Write a Python LRU cache class with get and put methods and O(1) "
        "operations. Output only code."
    ),
]

_axclrt.AXCLRTSession.__del__ = lambda self: None


def cmm_used():
    result = subprocess.run(
        ["/usr/bin/axcl/axcl-smi"], capture_output=True, text=True, check=True
    )
    match = re.search(r"(\d+)\s*MiB\s*/\s*7040\s*MiB", result.stdout)
    if match:
        return int(match.group(1))
    raise RuntimeError("Unable to parse AXCL CMM usage")


def system_metrics():
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, value = line.split(":", 1)
        memory[name] = int(value.strip().split()[0]) * 1024
    temperatures = {}
    for path in sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp")):
        zone = path.parent.name
        try:
            temperatures[zone] = int(path.read_text()) / 1000.0
        except (OSError, ValueError):
            continue
    smi = subprocess.run(
        ["/usr/bin/axcl/axcl-smi"], capture_output=True, text=True, check=True
    )
    temp_match = re.search(r"\|\s*--\s+(\d+)C", smi.stdout)
    return {
        "cmm_mib": cmm_used(),
        "ram_used_mib": (
            memory["MemTotal"] - memory["MemAvailable"]
        ) / 2**20,
        "ram_available_mib": memory["MemAvailable"] / 2**20,
        "swap_used_mib": (
            memory["SwapTotal"] - memory["SwapFree"]
        ) / 2**20,
        "cpu_temperatures_c": temperatures,
        "npu_temperature_c": (
            float(temp_match.group(1)) if temp_match else None
        ),
        "throttling": subprocess.run(
            ["vcgencmd", "get_throttled"], capture_output=True,
            text=True, check=False
        ).stdout.strip(),
    }


def load_model(path):
    return axe.InferenceSession(str(path), providers=PROVIDERS)


def close_model(session):
    inner = session._sess
    inner._unload()
    if inner in _axclrt._all_model_instances:
        _axclrt._all_model_instances.remove(inner)


def execute(session, feed, group):
    values = session.run(None, feed, shape_group=group)
    outputs = {
        meta.name: np.array(value, copy=True)
        for meta, value in zip(session.get_outputs(group), values)
    }
    if any(not np.isfinite(value).all() for value in outputs.values()):
        raise FloatingPointError("NPU layer produced nonfinite output")
    return outputs


def cache_output(outputs, prefix, length):
    candidates = [
        value for name, value in outputs.items()
        if name.lower().startswith(prefix) and value.shape == (1, length, KV_DIM)
    ]
    if len(candidates) != 1:
        raise RuntimeError(f"Cannot identify {prefix} cache: {list(outputs)}")
    return candidates[0]


class HybridLLM:
    def __init__(self, threads=2, allocate_host_kv=True):
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL / "tokenizer", local_files_only=True
        )
        self.valid_ids = np.array(sorted({
            token_id for token_id in self.tokenizer.get_vocab().values()
            if 0 <= token_id < VOCAB
        }))
        self.embeddings = np.memmap(
            MODEL / "model.embed_tokens.weight.bfloat16.bin",
            mode="r", dtype=np.uint16, shape=(VOCAB, HIDDEN)
        )
        self.npu = {}
        self.load_events = 0
        self.unload_events = 0
        self.cpu = [
            CPUTransformerINT4(layer, max_positions=KV_LEN, threads=threads)
            for layer in range(RESIDENT_LAYERS, LAYERS)
        ]
        self.head = CPUHeadINT4(threads=threads)
        if allocate_host_kv:
            self.k = np.zeros(
                (RESIDENT_LAYERS, 1, KV_LEN, KV_DIM), dtype=BF16
            )
            self.v = np.zeros_like(self.k)
        else:
            self.k = None
            self.v = None
        self.position = 0

    def load_npu(self):
        before = cmm_used()
        print(f"Initial CMM: {before} MiB")
        for layer in range(RESIDENT_LAYERS):
            self.npu[layer] = load_model(
                MODEL / f"qwen2_p128_l{layer}_together.axmodel"
            )
            self.load_events += 1
            used = cmm_used()
            print(f"Resident NPU layer {layer + 1}/{RESIDENT_LAYERS}: {used} MiB")
        used = cmm_used()
        if len(self.npu) != RESIDENT_LAYERS or used >= 7040:
            raise RuntimeError(f"42-layer residency check failed: {used} MiB")
        print(f"Loaded {len(self.npu)} NPU layers; CMM={used} MiB")

    def reset(self):
        self.k.fill(0)
        self.v.fill(0)
        for layer in self.cpu:
            layer.reset()
        self.position = 0

    def embed(self, ids):
        return np.array(self.embeddings[ids], copy=True).view(BF16)

    def run_npu(self, layer, hidden, position, group, mask, indices):
        if group == 1:
            k_cache = np.zeros((1, 1, HIDDEN), dtype=BF16)
            v_cache = np.zeros((1, 1, HIDDEN), dtype=BF16)
        else:
            k_cache = self.k[layer]
            v_cache = self.v[layer]
        feed = {
            "K_cache": k_cache,
            "V_cache": v_cache,
            "indices": indices,
            "input": np.ascontiguousarray(hidden),
            "mask": mask,
        }
        output = execute(self.npu[layer], feed, group)
        length = PREFILL if group == 1 else 1
        self.k[layer, :, position:position + length, :] = cache_output(
            output, "k", length
        )[:, :length, :]
        self.v[layer, :, position:position + length, :] = cache_output(
            output, "v", length
        )[:, :length, :]
        return output["output"]

    def prefill(self, ids):
        count = len(ids)
        if not 0 < count <= PREFILL:
            raise ValueError("prompt must contain 1..128 tokens")
        hidden = np.zeros((1, PREFILL, HIDDEN), dtype=BF16)
        hidden[0, :count] = self.embed(ids)
        indices = np.arange(PREFILL, dtype=np.uint32).reshape(1, PREFILL)
        mask = np.full((1, PREFILL, PREFILL), -65536, dtype=BF16)
        for row in range(PREFILL):
            mask[0, row, :row + 1] = 0
        for layer in range(RESIDENT_LAYERS):
            hidden = self.run_npu(layer, hidden, 0, 1, mask, indices)
        hidden = np.asarray(hidden[0, :count], dtype=np.float32)
        for layer in self.cpu:
            hidden = layer.prefill(hidden)
        self.position = count
        return self.head.run(hidden[-1])

    def decode(self, token):
        if self.position >= KV_LEN:
            raise RuntimeError("context capacity reached")
        hidden = self.embed([token]).reshape(1, 1, HIDDEN)
        indices = np.array([[self.position]], dtype=np.uint32)
        mask = np.full((1, 1, KV_LEN + 1), -65536, dtype=BF16)
        mask[:, :, :self.position] = 0
        mask[:, :, -1] = 0
        for layer in range(RESIDENT_LAYERS):
            hidden = self.run_npu(
                layer, hidden, self.position, 0, mask, indices
            )
        hidden = np.asarray(hidden.reshape(HIDDEN), dtype=np.float32)
        for layer in self.cpu:
            hidden = layer.step(hidden)
        self.position += 1
        return self.head.run(hidden)

    def generate(self, prompt, limit, run_id):
        self.reset()
        messages = [
            {"role": "system", "content": "You are a Python coding assistant."},
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        ids = np.asarray(self.tokenizer.encode(text, add_special_tokens=False))
        print(f"Prompt tokens: {len(ids)}")
        start = time.perf_counter()
        metrics_before = system_metrics()
        prefill_start = time.perf_counter()
        logits = self.prefill(ids)
        prefill_seconds = time.perf_counter() - prefill_start
        generated = []
        timings = []
        first_token_seconds = None
        stop_ids = {self.tokenizer.eos_token_id, 151643, 151645}
        for _ in range(limit):
            token = int(self.valid_ids[np.argmax(logits[self.valid_ids])])
            if first_token_seconds is None:
                first_token_seconds = time.perf_counter() - start
            if token in stop_ids:
                break
            generated.append(token)
            if len(generated) >= limit:
                break
            decode_start = time.perf_counter()
            logits = self.decode(token)
            timings.append(time.perf_counter() - decode_start)
        total = time.perf_counter() - start
        response = self.tokenizer.decode(generated, skip_special_tokens=True)
        metrics_after = system_metrics()
        decode_stats = {
            "mean_seconds": float(np.mean(timings)) if timings else None,
            "median_seconds": float(np.median(timings)) if timings else None,
            "p95_seconds": (
                float(np.percentile(timings, 95)) if timings else None
            ),
            "sustained_tokens_per_second": (
                float(1.0 / np.mean(timings)) if timings else None
            ),
        }
        result = {
            "run": run_id,
            "prompt": prompt,
            "response": response,
            "token_ids": generated,
            "prefill_seconds": prefill_seconds,
            "time_to_first_token_seconds": first_token_seconds,
            "decode_seconds": timings,
            "decode_stats": decode_stats,
            "visible_tokens": len(generated),
            "position": self.position,
            "resident_npu_layers": len(self.npu),
            "cpu_layers": [layer.layer for layer in self.cpu],
            "cmm_mib_after": cmm_used(),
            "total_seconds": total,
            "metrics_before": metrics_before,
            "metrics_after": metrics_after,
            "npu_load_events_before_generation": self.load_events,
            "npu_load_events_after_generation": self.load_events,
            "npu_unload_events_before_generation": self.unload_events,
            "npu_unload_events_after_generation": self.unload_events,
        }
        path = RESULTS / f"qwen14b_hybrid_cpu_run{run_id}.json"
        path.write_text(json.dumps(result, indent=2))
        print(response)
        print(json.dumps({
            "prefill_seconds": prefill_seconds,
            "time_to_first_token_seconds": first_token_seconds,
            "decode_stats": decode_stats,
            "visible_tokens": len(generated),
            "total_seconds": total,
            "cmm_mib_after": result["cmm_mib_after"],
        }, indent=2))
        return generated

    def close(self):
        for session in self.npu.values():
            close_model(session)
            self.unload_events += 1
        self.npu.clear()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--prompt-set", choices=("single", "five"), default="single")
    args = parser.parse_args()
    llm = None
    try:
        llm = HybridLLM(threads=args.threads)
        llm.load_npu()
        baseline = None
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        prompts = CODING_PROMPTS if args.prompt_set == "five" else [
            args.prompt or PROMPT
        ]
        if args.prompt_set == "five" and args.prompt is not None:
            parser.error("--prompt and --prompt-set five cannot be combined")
        for prompt_index, prompt in enumerate(prompts, start=1):
            baseline = None
            repeats = 1 if args.prompt_set == "five" else args.repeat
            for run in range(1, repeats + 1):
                tokens = llm.generate(
                    prompt, args.max_new_tokens,
                    f"{run_id}_p{prompt_index}_r{run}"
                )
                if baseline is None:
                    baseline = tokens
                else:
                    print("Reset reproducibility:", tokens == baseline)
    finally:
        if llm is not None:
            llm.close()
        _axclrt._finalize_axclrt()
        atexit.unregister(_axclrt._finalize_axclrt)
        _axclrt._all_model_instances.clear()
        gc.collect()
        subprocess.run(["/usr/bin/axcl/axcl-smi"], check=False)


if __name__ == "__main__":
    main()
