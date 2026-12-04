import atexit
import gc
import importlib.util
import json
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks/m34"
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


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def finite(value):
    return bool(np.isfinite(np.asarray(value).astype(np.float32)).all())


def trace_decode(model, token, helper):
    position = model.position
    traces = []
    originals = []
    for layer in range(model.LAYERS):
        session = model.npu[layer]
        original = session.decode
        originals.append((session, original))

        def traced(feed, pos, original=original, layer=layer):
            output = original(feed, pos)
            traces.append((layer, np.array(output, copy=True)))
            return output

        session.decode = traced
    started = time.perf_counter()
    logits = model.decode(int(token))
    decode_ms = (time.perf_counter() - started) * 1000.0
    for session, original in originals:
        session.decode = original
    traces.sort(key=lambda row: row[0])
    caches = []
    for layer in range(model.LAYERS):
        session = model.npu[layer]
        key = helper.copy_device_to_host(
            session, "K_cache", (1, KV_LEN, KV_DIM), model.BF16
        )[0, position].copy()
        value = helper.copy_device_to_host(
            session, "V_cache", (1, KV_LEN, KV_DIM), model.BF16
        )[0, position].copy()
        caches.append({"k": key, "v": value})
    return {
        "hidden": [row[1] for row in traces],
        "logits": np.array(logits, copy=True),
        "caches": caches,
        "decode_ms": decode_ms,
    }


def replay_prompt(model, prompt_ids):
    model.reset()
    model.prefill(np.asarray(prompt_ids))


def device_caches(model, helper):
    result = []
    for layer in range(model.LAYERS):
        session = model.npu[layer]
        result.append({
            "k": helper.copy_device_to_host(
                session, "K_cache", (1, KV_LEN, KV_DIM), model.BF16
            ),
            "v": helper.copy_device_to_host(
                session, "V_cache", (1, KV_LEN, KV_DIM), model.BF16
            ),
        })
    return result


def group_run(group, layer, hidden, prefix, candidates, committed, model):
    k_cache = np.zeros((1, CAPACITY, KV_DIM), dtype=model.BF16)
    v_cache = np.zeros_like(k_cache)
    k_cache[0, :prefix] = committed[layer]["k"][0, :prefix]
    v_cache[0, :prefix] = committed[layer]["v"][0, :prefix]
    positions = np.arange(prefix, prefix + WIDTH, dtype=np.uint32).reshape(1, WIDTH)
    mask = np.full(
        (1, WIDTH, CAPACITY + WIDTH), -65536, dtype=model.BF16
    )
    for row in range(WIDTH):
        mask[0, row, :prefix] = 0
        mask[0, row, CAPACITY:CAPACITY + row + 1] = 0
    group.upload("K_cache", k_cache)
    group.upload("V_cache", v_cache)
    group.upload("indices", positions)
    group.upload(
        "input", np.ascontiguousarray(hidden.reshape(1, WIDTH, HIDDEN))
    )
    group.upload("mask", mask)
    group.execute()
    return (
        group.download("output"),
        group.download("K_cache_out"),
        group.download("V_cache_out"),
    )


def main():
    helper = load_module("m34b_layer0_helper", HELPER_PATH)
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

        replay_prompt(model, prompt_ids)
        sequential = []
        for token in CANDIDATES:
            sequential.append(trace_decode(model, token, helper))

        replay_prompt(model, prompt_ids)
        committed = device_caches(model, helper)
        hidden = model.embed(CANDIDATES).reshape(1, WIDTH, HIDDEN)
        verified_layers = []
        for layer in range(model.LAYERS):
            output, key, value = group_run(
                groups[layer], layer, hidden, len(prompt_ids), CANDIDATES,
                committed, model
            )
            verified_layers.append({
                "hidden": output.copy(),
                "k": key.copy(),
                "v": value.copy(),
            })
            hidden = output

        after = device_caches(model, helper)
        rows = []
        for position in range(WIDTH):
            layer_rows = []
            for layer in range(model.LAYERS):
                seq = sequential[position]
                seq_hidden = seq["hidden"][layer]
                ver_hidden = verified_layers[layer]["hidden"][
                    :, position:position + 1
                ]
                seq_k = seq["caches"][layer]["k"]
                seq_v = seq["caches"][layer]["v"]
                ver_k = verified_layers[layer]["k"][0, position]
                ver_v = verified_layers[layer]["v"][0, position]
                layer_rows.append({
                    "layer": layer,
                    "hidden_exact": bool(np.array_equal(seq_hidden, ver_hidden)),
                    "k_exact": bool(np.array_equal(seq_k, ver_k)),
                    "v_exact": bool(np.array_equal(seq_v, ver_v)),
                    "hidden_finite": finite(seq_hidden) and finite(ver_hidden),
                    "k_finite": finite(seq_k) and finite(ver_k),
                    "v_finite": finite(seq_v) and finite(ver_v),
                    "hidden_max_abs": float(np.max(np.abs(
                        seq_hidden.astype(np.float32)
                        - ver_hidden.astype(np.float32)
                    ))),
                    "k_max_abs": float(np.max(np.abs(
                        seq_k.astype(np.float32) - ver_k.astype(np.float32)
                    ))),
                    "v_max_abs": float(np.max(np.abs(
                        seq_v.astype(np.float32) - ver_v.astype(np.float32)
                    ))),
                })
            rows.append({"position": position, "layers": layer_rows})

        verification_logits = []
        head_ms = []
        for position in range(WIDTH):
            started = time.perf_counter()
            logits = model.head_run(
                np.asarray(hidden[0, position], dtype=model.BF16)
            )
            head_ms.append((time.perf_counter() - started) * 1000.0)
            verification_logits.append(np.array(logits, copy=True))

        logits_exact = [
            bool(np.array_equal(
                sequential[position]["logits"], verification_logits[position]
            ))
            for position in range(WIDTH)
        ]
        greedy_seq = [
            int(model.valid_ids[np.argmax(row["logits"][model.valid_ids])])
            for row in sequential
        ]
        greedy_ver = [
            int(model.valid_ids[np.argmax(logits[model.valid_ids])])
            for logits in verification_logits
        ]
        first_rejection = next(
            (
                index
                for index, (candidate, prediction)
                in enumerate(zip(CANDIDATES, greedy_ver))
                if candidate != prediction
            ),
            None,
        )
        early_head_calls = (
            WIDTH if first_rejection is None else first_rejection + 1
        )
        prefix_immutable = all(
            np.array_equal(
                committed[layer]["k"][:, :len(prompt_ids)],
                after[layer]["k"][:, :len(prompt_ids)],
            )
            and np.array_equal(
                committed[layer]["v"][:, :len(prompt_ids)],
                after[layer]["v"][:, :len(prompt_ids)],
            )
            for layer in range(model.LAYERS)
        )
        correctness = all(
            row["hidden_exact"]
            and row["k_exact"]
            and row["v_exact"]
            and row["hidden_finite"]
            and row["k_finite"]
            and row["v_finite"]
            for position in rows
            for row in position["layers"]
        ) and all(logits_exact) and prefix_immutable
        payload = {
            "benchmark": "M34B full-model device-cache correctness",
            "layers": model.LAYERS,
            "shape_group": GROUP,
            "capacity": CAPACITY,
            "width": WIDTH,
            "prompt_token_ids": prompt_ids,
            "candidate_token_ids": CANDIDATES,
            "rows": rows,
            "logits_exact_by_position": logits_exact,
            "greedy_sequential": greedy_seq,
            "greedy_verification": greedy_ver,
            "first_rejection_position": first_rejection,
            "early_head_calls": early_head_calls,
            "full_head_calls": WIDTH,
            "head_ms": head_ms,
            "sequential_decode_ms": [
                row["decode_ms"] for row in sequential
            ],
            "committed_device_cache_immutable": prefix_immutable,
            "correctness_pass": correctness,
            "metrics_before": before,
            "metrics_loaded": runtime.system_metrics(),
        }
        (OUT / "m34b_full_results.json").write_text(
            json.dumps(payload, indent=2) + "\n"
        )
        print(json.dumps({
            "correctness_pass": correctness,
            "first_rejection_position": first_rejection,
            "early_head_calls": early_head_calls,
            "full_head_calls": WIDTH,
            "resident_cmm_mib": payload["metrics_loaded"]["cmm_mib"],
        }, indent=2))
    finally:
        for group in groups:
            group.close()
        model.close()
        cleanup = runtime.system_metrics()
        (OUT / "m34b_full_cleanup.json").write_text(
            json.dumps(cleanup, indent=2) + "\n"
        )
        runtime._axclrt._finalize_axclrt()
        atexit.unregister(runtime._axclrt._finalize_axclrt)
        runtime._axclrt._all_model_instances.clear()
        gc.collect()


if __name__ == "__main__":
    main()
