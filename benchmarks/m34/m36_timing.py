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
M35_PATH = OUT / "m35_timing.py"
FULL_PATH = OUT / "m34b_full.py"
HELPER_PATH = OUT / "m34b_layer0.py"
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


def output_ptr(group, name):
    index = group.output_names.index(name)
    ptr = group.ffi.new("void **")
    size = group.ffi.new("uint64_t *")
    group.check(
        group.axcl.axclrt_lib.axclrtEngineGetOutputBufferByIndex(
            group.io[0], index, ptr, size
        ),
        "Get chain output",
    )
    return ptr[0], int(size[0])


def bind_hidden_chain(groups):
    for previous, current in zip(groups, groups[1:]):
        source, source_size = output_ptr(previous, "output")
        input_index = current.input_names.index("input")
        expected = current.input_meta[input_index]
        expected_size = int(np.prod(expected.shape)) * expected.dtype.itemsize
        if source_size < expected_size:
            raise RuntimeError("Hidden chain buffer is too small")
        current.check(
            current.axcl.axclrt_lib.axclrtEngineSetInputBufferByIndex(
                current.io[0], input_index, source, source_size
            ),
            "Bind device-resident hidden chain",
        )


def allocate_outputs(model):
    return [
        {
            "hidden": np.empty((1, WIDTH, HIDDEN), dtype=model.BF16),
            "k": np.empty((1, WIDTH, KV_DIM), dtype=model.BF16),
            "v": np.empty((1, WIDTH, KV_DIM), dtype=model.BF16),
        }
        for _ in range(model.LAYERS)
    ]


def diagnostic_readback(groups, outputs):
    for layer, group in enumerate(groups):
        m35.download_into(group, "output", outputs[layer]["hidden"])


def timed_cycle(model, groups, prefix, outputs):
    started_cycle = time.perf_counter()
    hidden = model.embed(CANDIDATES).reshape(1, WIDTH, HIDDEN)
    cache_ms = []
    h2d_ms = []
    npu_ms = []
    d2h_ms = []
    for layer in range(model.LAYERS):
        started = time.perf_counter()
        m35.prepare_persistent_kv(
            groups[layer], model.npu[layer], prefix, model
        )
        cache_ms.append((time.perf_counter() - started) * 1000.0)
        if layer == 0:
            started = time.perf_counter()
            groups[layer].upload("input", np.ascontiguousarray(hidden))
            h2d_ms.append((time.perf_counter() - started) * 1000.0)
        else:
            h2d_ms.append(0.0)
        started = time.perf_counter()
        groups[layer].execute()
        npu_ms.append((time.perf_counter() - started) * 1000.0)
        started = time.perf_counter()
        m35.download_into(groups[layer], "K_cache_out", outputs[layer]["k"])
        m35.download_into(groups[layer], "V_cache_out", outputs[layer]["v"])
        if layer == model.LAYERS - 1:
            m35.download_into(
                groups[layer], "output", outputs[layer]["hidden"]
            )
        d2h_ms.append((time.perf_counter() - started) * 1000.0)
    wall_ms = (time.perf_counter() - started_cycle) * 1000.0
    return {
        "outputs": outputs,
        "final_hidden": outputs[-1]["hidden"],
        "cache_management_ms": sum(cache_ms),
        "device_to_device_kv_ms": sum(cache_ms),
        "host_to_device_ms": sum(h2d_ms),
        "npu_execution_ms": sum(npu_ms),
        "device_to_host_ms": sum(d2h_ms),
        "verification_ms": wall_ms,
        "component_sum_ms": sum(cache_ms) + sum(h2d_ms) + sum(npu_ms) + sum(d2h_ms),
    }


def correctness(model, full, helper, groups, prompt_ids, prefix, committed):
    full.replay_prompt(model, prompt_ids)
    sequential = [
        full.trace_decode(model, token, helper)
        for token in CANDIDATES
    ]
    full.replay_prompt(model, prompt_ids)
    before = full.device_caches(model, helper)
    cycle = timed_cycle(model, groups, prefix, allocate_outputs(model))
    diagnostic_readback(groups, cycle["outputs"])
    after = full.device_caches(model, helper)
    hidden_exact = True
    k_exact = True
    v_exact = True
    finite_all = True
    for position in range(WIDTH):
        seq = sequential[position]
        for layer in range(model.LAYERS):
            ver = cycle["outputs"][layer]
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
    logits = [
        model.head_run(np.asarray(
            cycle["final_hidden"][0, position], dtype=model.BF16
        ))
        for position in range(WIDTH)
    ]
    logits_exact = [
        np.array_equal(sequential[position]["logits"], logits[position])
        for position in range(WIDTH)
    ]
    immutable = all(
        np.array_equal(
            before[layer]["k"][:, :prefix],
            after[layer]["k"][:, :prefix],
        )
        and np.array_equal(
            before[layer]["v"][:, :prefix],
            after[layer]["v"][:, :prefix],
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
    global m35
    m35 = load_module("m36_m35", M35_PATH)
    helper = load_module("m36_helper", HELPER_PATH)
    full = load_module("m36_full", FULL_PATH)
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
    prefix = len(prompt_ids)
    before = runtime.system_metrics()
    groups = []
    try:
        model.load()
        for layer in range(model.LAYERS):
            groups.append(helper.ExactGroupIO(
                model.npu[layer].session, GROUP
            ))
        m35.static_group_setup(groups, prefix, model)
        bind_hidden_chain(groups)
        full.replay_prompt(model, prompt_ids)
        committed = full.device_caches(model, helper)
        before_check = correctness(
            model, full, helper, groups, prompt_ids, prefix, committed
        )
        if not before_check["pass"]:
            raise RuntimeError(
                f"Correctness before timing failed: {before_check}"
            )
        full.replay_prompt(model, prompt_ids)
        committed = full.device_caches(model, helper)
        outputs = allocate_outputs(model)
        for _ in range(WARMUPS):
            timed_cycle(model, groups, prefix, outputs)

        samples = []
        head_samples = []
        for _ in range(MEASURED):
            cycle = timed_cycle(model, groups, prefix, outputs)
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
            model, full, helper, groups, prompt_ids, prefix, committed
        )
        if not after_check["pass"]:
            raise RuntimeError(
                f"Correctness after timing failed: {after_check}"
            )

        payload = {
            "benchmark": "M36 device-resident hidden chaining timing",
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
                "device_to_device_kv_ms": stats(
                    [row["device_to_device_kv_ms"] for row in samples]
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
                        "device_to_device_kv_ms",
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
        (OUT / "m36_timing_results.json").write_text(
            json.dumps(payload, indent=2) + "\n"
        )
        print(json.dumps(payload["timing"], indent=2))
    finally:
        for group in groups:
            group.close()
        model.close()
        cleanup = runtime.system_metrics()
        (OUT / "m36_timing_cleanup.json").write_text(
            json.dumps(cleanup, indent=2) + "\n"
        )
        runtime._axclrt._finalize_axclrt()
        atexit.unregister(runtime._axclrt._finalize_axclrt)
        runtime._axclrt._all_model_instances.clear()
        gc.collect()


if __name__ == "__main__":
    main()
