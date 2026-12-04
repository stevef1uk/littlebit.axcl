import atexit
import gc
import importlib.util
import json
import statistics
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks/m34"
HELPER_PATH = OUT / "m34b_layer0.py"
FULL_PATH = OUT / "m34b_full.py"
PROMPT = (
    "Write a Python function add_numbers(a, b) that returns their sum. "
    "Output only code."
)
CANDIDATES = [73594, 12669, 198, 750]
WIDTH = 4
CAPACITY = 512
KV_LEN = 2047
HIDDEN = 3584
KV_DIM = 512
GROUP = 4
WARMUPS = 3
MEASURED = 10


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def finite(value):
    return bool(np.isfinite(np.asarray(value).astype(np.float32)).all())


def stats(values):
    values = [float(value) for value in values]
    return {
        "mean_ms": statistics.fmean(values),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "samples": values,
    }


def prepare_inputs(committed, layer, prefix, hidden, model):
    started = time.perf_counter()
    k_cache = np.zeros((1, CAPACITY, KV_DIM), dtype=model.BF16)
    v_cache = np.zeros_like(k_cache)
    k_cache[0, :prefix] = committed[layer]["k"][0, :prefix]
    v_cache[0, :prefix] = committed[layer]["v"][0, :prefix]
    positions = np.arange(
        prefix, prefix + WIDTH, dtype=np.uint32
    ).reshape(1, WIDTH)
    mask = np.full(
        (1, WIDTH, CAPACITY + WIDTH), -65536, dtype=model.BF16
    )
    for row in range(WIDTH):
        mask[0, row, :prefix] = 0
        mask[0, row, CAPACITY:CAPACITY + row + 1] = 0
    return {
        "K_cache": k_cache,
        "V_cache": v_cache,
        "indices": positions,
        "input": np.ascontiguousarray(hidden.reshape(1, WIDTH, HIDDEN)),
        "mask": mask,
        "cache_management_ms": (time.perf_counter() - started) * 1000.0,
    }


def timed_cycle(model, groups, committed, prefix):
    cycle_started = time.perf_counter()
    hidden = model.embed(CANDIDATES).reshape(1, WIDTH, HIDDEN)
    cache_ms = []
    h2d_ms = []
    npu_ms = []
    d2h_ms = []
    layers = []
    for layer in range(model.LAYERS):
        feed = prepare_inputs(committed, layer, prefix, hidden, model)
        cache_ms.append(feed.pop("cache_management_ms"))
        started = time.perf_counter()
        for name, value in feed.items():
            groups[layer].upload(name, value)
        h2d_ms.append((time.perf_counter() - started) * 1000.0)
        started = time.perf_counter()
        groups[layer].execute()
        npu_ms.append((time.perf_counter() - started) * 1000.0)
        started = time.perf_counter()
        output = groups[layer].download("output")
        key = groups[layer].download("K_cache_out")
        value = groups[layer].download("V_cache_out")
        d2h_ms.append((time.perf_counter() - started) * 1000.0)
        layers.append({"hidden": output, "k": key, "v": value})
        hidden = output
    wall_ms = (time.perf_counter() - cycle_started) * 1000.0
    return {
        "layers": layers,
        "final_hidden": hidden,
        "cache_management_ms": sum(cache_ms),
        "host_to_device_ms": sum(h2d_ms),
        "npu_execution_ms": sum(npu_ms),
        "device_to_host_ms": sum(d2h_ms),
        "verification_ms": wall_ms,
        "component_sum_ms": sum(cache_ms) + sum(h2d_ms) + sum(npu_ms) + sum(d2h_ms),
    }


def correctness(model, full, helper, groups, prompt_ids, committed):
    full.replay_prompt(model, prompt_ids)
    sequential = [
        full.trace_decode(model, token, helper)
        for token in CANDIDATES
    ]
    full.replay_prompt(model, prompt_ids)
    before = full.device_caches(model, helper)
    verified = timed_cycle(model, groups, committed, len(prompt_ids))
    after = full.device_caches(model, helper)
    hidden_exact = True
    k_exact = True
    v_exact = True
    finite_all = True
    for position in range(WIDTH):
        seq = sequential[position]
        for layer in range(model.LAYERS):
            ver = verified["layers"][layer]
            seq_hidden = seq["hidden"][layer]
            ver_hidden = ver["hidden"][:, position:position + 1]
            seq_k = seq["caches"][layer]["k"]
            seq_v = seq["caches"][layer]["v"]
            ver_k = ver["k"][0, position]
            ver_v = ver["v"][0, position]
            hidden_exact &= np.array_equal(seq_hidden, ver_hidden)
            k_exact &= np.array_equal(seq_k, ver_k)
            v_exact &= np.array_equal(seq_v, ver_v)
            finite_all &= (
                finite(seq_hidden)
                and finite(ver_hidden)
                and finite(seq_k)
                and finite(ver_k)
                and finite(seq_v)
                and finite(ver_v)
            )
    logits = []
    for position in range(WIDTH):
        logits.append(model.head_run(
            np.asarray(verified["final_hidden"][0, position], dtype=model.BF16)
        ))
    logits_exact = [
        np.array_equal(sequential[position]["logits"], logits[position])
        for position in range(WIDTH)
    ]
    immutable = all(
        np.array_equal(
            before[layer]["k"][:, :len(prompt_ids)],
            after[layer]["k"][:, :len(prompt_ids)],
        )
        and np.array_equal(
            before[layer]["v"][:, :len(prompt_ids)],
            after[layer]["v"][:, :len(prompt_ids)],
        )
        for layer in range(model.LAYERS)
    )
    return {
        "hidden_exact": hidden_exact,
        "k_exact": k_exact,
        "v_exact": v_exact,
        "logits_exact": all(logits_exact),
        "logits_exact_by_position": logits_exact,
        "finite": finite_all,
        "committed_device_cache_immutable": immutable,
        "pass": (
            hidden_exact and k_exact and v_exact and all(logits_exact)
            and finite_all and immutable
        ),
    }


def main():
    helper = load_module("m34c_helper", HELPER_PATH)
    full = load_module("m34c_full", FULL_PATH)
    runtime = helper.load_runtime()
    model = runtime.Qwen7B()
    model.LAYERS = runtime.LAYERS
    model.KV_LEN = runtime.KV_LEN
    model.KV_DIM = runtime.KV_DIM
    model.BF16 = runtime.BF16
    tokenizer = runtime.AutoTokenizer.from_pretrained(
        runtime.MODEL, local_files_only=True
    )
    text = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "You are a Python coding assistant."},
            {"role": "user", "content": PROMPT},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_ids = [
        int(x) for x in tokenizer.encode(text, add_special_tokens=False)
    ]
    before = runtime.system_metrics()
    groups = []
    try:
        model.load()
        for layer in range(model.LAYERS):
            groups.append(helper.ExactGroupIO(
                model.npu[layer].session, GROUP
            ))
        full.replay_prompt(model, prompt_ids)
        committed = full.device_caches(model, helper)

        before_check = correctness(
            model, full, helper, groups, prompt_ids, committed
        )
        if not before_check["pass"]:
            raise RuntimeError(
                f"Correctness before timing failed: {before_check}"
            )
        full.replay_prompt(model, prompt_ids)
        committed = full.device_caches(model, helper)

        for _ in range(WARMUPS):
            timed_cycle(model, groups, committed, len(prompt_ids))

        samples = []
        head_samples = []
        for _ in range(MEASURED):
            cycle = timed_cycle(
                model, groups, committed, len(prompt_ids)
            )
            samples.append(cycle)
            for position in range(WIDTH):
                started = time.perf_counter()
                model.head_run(np.asarray(
                    cycle["final_hidden"][0, position],
                    dtype=model.BF16,
                ))
                head_samples.append(
                    (time.perf_counter() - started) * 1000.0
                )

        full.replay_prompt(model, prompt_ids)
        committed = full.device_caches(model, helper)
        after_check = correctness(
            model, full, helper, groups, prompt_ids, committed
        )
        if not after_check["pass"]:
            raise RuntimeError(
                f"Correctness after timing failed: {after_check}"
            )

        payload = {
            "benchmark": "M34C full-model four-position timing",
            "layers": model.LAYERS,
            "shape_group": GROUP,
            "capacity": CAPACITY,
            "width": WIDTH,
            "warmup_cycles": WARMUPS,
            "measured_cycles": MEASURED,
            "prompt_token_ids": prompt_ids,
            "candidate_token_ids": CANDIDATES,
            "correctness_before": before_check,
            "correctness_after": after_check,
            "timing": {
                "verification_ms": stats(
                    [row["verification_ms"] for row in samples]
                ),
                "component_sum_ms": stats(
                    [row["component_sum_ms"] for row in samples]
                ),
                "cache_management_ms": stats(
                    [row["cache_management_ms"] for row in samples]
                ),
                "host_to_device_ms": stats(
                    [row["host_to_device_ms"] for row in samples]
                ),
                "npu_execution_ms": stats(
                    [row["npu_execution_ms"] for row in samples]
                ),
                "device_to_host_ms": stats(
                    [row["device_to_host_ms"] for row in samples]
                ),
                "vocabulary_head_ms": stats(head_samples),
            },
            "per_cycle": [
                {
                    key: row[key]
                    for key in (
                        "verification_ms",
                        "component_sum_ms",
                        "cache_management_ms",
                        "host_to_device_ms",
                        "npu_execution_ms",
                        "device_to_host_ms",
                    )
                }
                for row in samples
            ],
            "metrics_before": before,
            "metrics_loaded": runtime.system_metrics(),
        }
        (OUT / "m34c_timing_results.json").write_text(
            json.dumps(payload, indent=2) + "\n"
        )
        print(json.dumps(payload["timing"], indent=2))
    finally:
        for group in groups:
            group.close()
        model.close()
        cleanup = runtime.system_metrics()
        (OUT / "m34c_timing_cleanup.json").write_text(
            json.dumps(cleanup, indent=2) + "\n"
        )
        runtime._axclrt._finalize_axclrt()
        atexit.unregister(runtime._axclrt._finalize_axclrt)
        runtime._axclrt._all_model_instances.clear()
        gc.collect()


if __name__ == "__main__":
    main()
