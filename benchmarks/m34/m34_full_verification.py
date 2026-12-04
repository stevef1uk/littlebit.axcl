import atexit
import argparse
import gc
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks/m34"
OUT.mkdir(parents=True, exist_ok=True)
RUNTIME_PATH = ROOT / "runtime/qwen7b_m31_persistent_kv.py"
PREFIXES = [4, 128, 256, 512]
VERIFY_GROUP = 4
CAPACITY = 512
WIDTH = 4
STOP_IDS = {151643, 151645}
ORIGINAL_CODING_PROMPT = (
    "Write a Python function add_numbers(a, b) that returns their sum. "
    "Output only code."
)
ORIGINAL_GENERATED_IDS = [
    73594, 12669, 198, 750, 912, 32964, 2877, 11
]


def load_runtime():
    spec = importlib.util.spec_from_file_location("m31_runtime_m34", RUNTIME_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {RUNTIME_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def mean(values):
    return float(statistics.fmean(values)) if values else 0.0


def greedy(logits, valid_ids):
    return int(valid_ids[np.argmax(logits[valid_ids])])


def timed_head(model, hidden):
    started = time.perf_counter()
    logits = model.head_run(hidden)
    return logits, (time.perf_counter() - started) * 1000.0


def sequential_step(model, token):
    position = model.position
    layer_hidden = []
    originals = []
    for layer in range(model.LAYERS):
        session = model.npu[layer]
        original = session.decode
        originals.append((session, original))

        def traced(feed, pos, original=original, layer=layer):
            output = original(feed, pos)
            layer_hidden.append((layer, np.array(output, copy=True)))
            return output

        session.decode = traced
    started = time.perf_counter()
    logits = model.decode(int(token))
    decode_ms = (time.perf_counter() - started) * 1000.0
    for session, original in originals:
        session.decode = original
    layer_hidden.sort(key=lambda row: row[0])
    layer_hidden = [row[1] for row in layer_hidden]
    head_ms = None
    transformer_ms = decode_ms
    return {
        "hidden": layer_hidden,
        "final_hidden": np.array(layer_hidden[-1], copy=True),
        "logits": np.array(logits, copy=True),
        "transformer_ms": transformer_ms,
        "head_ms": head_ms,
        "new_k": np.array(model.k[:, 0, position, :], copy=True),
        "new_v": np.array(model.v[:, 0, position, :], copy=True),
    }


def replay_prefix(model, tokens, prefix):
    model.reset()
    model.prefill(np.asarray(tokens[:prefix]))
    return {
        "k": np.array(model.k, copy=True),
        "v": np.array(model.v, copy=True),
        "position": model.position,
    }


def make_mask(prefix, dtype):
    mask = np.full(
        (1, WIDTH, CAPACITY + WIDTH), -65536, dtype=dtype
    )
    for row in range(WIDTH):
        mask[0, row, :prefix] = 0
        mask[0, row, CAPACITY:CAPACITY + row + 1] = 0
    return mask


def run_verification(model, prefix, candidates, snapshot):
    hidden = model.embed(candidates).reshape(1, WIDTH, model.HIDDEN)
    indices = np.arange(prefix, prefix + WIDTH, dtype=np.uint32).reshape(1, WIDTH)
    mask = make_mask(prefix, model.BF16)
    layer_rows = []
    prep_ms = []
    upload_ms = []
    execute_ms = []
    download_ms = []
    for layer in range(model.LAYERS):
        prep_started = time.perf_counter()
        k_cache = np.zeros((1, CAPACITY, model.KV_DIM), dtype=model.BF16)
        v_cache = np.zeros_like(k_cache)
        np.copyto(k_cache[0, :prefix], snapshot["k"][layer, 0, :prefix])
        np.copyto(v_cache[0, :prefix], snapshot["v"][layer, 0, :prefix])
        feed = {
            "K_cache": k_cache,
            "V_cache": v_cache,
            "indices": indices,
            "input": np.ascontiguousarray(hidden),
            "mask": mask,
        }
        prep_ms.append((time.perf_counter() - prep_started) * 1000.0)
        runner = model.npu[layer]
        upload_started = time.perf_counter()
        for name, value in feed.items():
            runner.upload(name, value)
        upload_ms.append((time.perf_counter() - upload_started) * 1000.0)
        execute_started = time.perf_counter()
        runner.execute(VERIFY_GROUP)
        execute_ms.append((time.perf_counter() - execute_started) * 1000.0)
        download_started = time.perf_counter()
        k_out = runner.download("K_cache_out", VERIFY_GROUP)
        v_out = runner.download("V_cache_out", VERIFY_GROUP)
        hidden = runner.download("output", VERIFY_GROUP)
        download_ms.append((time.perf_counter() - download_started) * 1000.0)
        layer_rows.append({
            "layer": layer,
            "hidden": np.array(hidden, copy=True),
            "k": np.array(k_out, copy=True),
            "v": np.array(v_out, copy=True),
        })
    return {
        "layers": layer_rows,
        "final_hidden": np.array(hidden, copy=True),
        "prep_ms": prep_ms,
        "upload_ms": upload_ms,
        "execute_ms": execute_ms,
        "download_ms": download_ms,
        "transformer_ms": sum(prep_ms) + sum(upload_ms) + sum(execute_ms) + sum(download_ms),
    }


def compare_case(model, prefix, candidates, snapshot):
    sequential_prefix = replay_prefix(model, snapshot["tokens"], prefix)
    sequential = []
    for token in candidates:
        sequential.append(sequential_step(model, int(token)))
    committed_k = np.array(model.k, copy=True)
    committed_v = np.array(model.v, copy=True)

    verification_prefix = replay_prefix(model, snapshot["tokens"], prefix)
    verification = run_verification(
        model, prefix, candidates, verification_prefix
    )
    verification_heads = []
    for row in range(WIDTH):
        logits, head_ms = timed_head(
            model, np.asarray(verification["final_hidden"][0, row], dtype=model.BF16)
        )
        verification_heads.append({
            "logits": logits,
            "head_ms": head_ms,
        })

    hidden_exact = True
    k_exact = True
    v_exact = True
    layer_diffs = []
    for row in range(WIDTH):
        for layer in range(model.LAYERS):
            seq_hidden = sequential[row]["hidden"][layer]
            ver_hidden = verification["layers"][layer]["hidden"][:, row:row + 1]
            seq_k = sequential[row]["new_k"][layer]
            seq_v = sequential[row]["new_v"][layer]
            ver_k = verification["layers"][layer]["k"][0, row]
            ver_v = verification["layers"][layer]["v"][0, row]
            h_ok = np.array_equal(seq_hidden, ver_hidden)
            k_ok = np.array_equal(seq_k, ver_k)
            v_ok = np.array_equal(seq_v, ver_v)
            hidden_exact &= h_ok
            k_exact &= k_ok
            v_exact &= v_ok
            if not (h_ok and k_ok and v_ok):
                layer_diffs.append({
                    "position": row,
                    "layer": layer,
                    "hidden_max_abs": float(np.max(np.abs(
                        seq_hidden.astype(np.float32) - ver_hidden.astype(np.float32)
                    ))),
                    "k_max_abs": float(np.max(np.abs(
                        seq_k.astype(np.float32) - ver_k.astype(np.float32)
                    ))),
                    "v_max_abs": float(np.max(np.abs(
                        seq_v.astype(np.float32) - ver_v.astype(np.float32)
                    ))),
                })

    logits_exact = [
        np.array_equal(sequential[row]["logits"], verification_heads[row]["logits"])
        for row in range(WIDTH)
    ]
    greedy_seq = [greedy(row["logits"], model.valid_ids) for row in sequential]
    greedy_ver = [greedy(row["logits"], model.valid_ids) for row in verification_heads]
    prefix_immutable = (
        np.array_equal(model.k[:, :, :prefix], verification_prefix["k"][:, :, :prefix])
        and np.array_equal(model.v[:, :, :prefix], verification_prefix["v"][:, :, :prefix])
    )
    first_rejection = None
    for index, (candidate, prediction) in enumerate(zip(candidates, greedy_ver)):
        if candidate != prediction:
            first_rejection = index
            break
        if prediction in STOP_IDS:
            break
    early_count = WIDTH if first_rejection is None else first_rejection + 1
    early_head_ms = sum(
        verification_heads[index]["head_ms"] for index in range(early_count)
    )
    return {
        "prefix": prefix,
        "candidate_token_ids": [int(x) for x in candidates],
        "greedy_sequential": greedy_seq,
        "greedy_verification": greedy_ver,
        "hidden_exact": hidden_exact,
        "logits_exact": all(logits_exact),
        "logits_exact_by_position": logits_exact,
        "kv_exact": k_exact and v_exact,
        "k_exact": k_exact,
        "v_exact": v_exact,
        "layer_diffs": layer_diffs,
        "prefix_cache_immutable": prefix_immutable,
        "first_rejection_position": first_rejection,
        "full_head_calls": WIDTH,
        "early_head_calls": early_count,
        "early_head_ms": early_head_ms,
        "full_head_ms": sum(row["head_ms"] for row in verification_heads),
        "sequential_transformer_ms": sum(row["transformer_ms"] for row in sequential),
        "sequential_head_ms": None,
        "sequential_nan_layers": [
            layer for row in sequential for layer, hidden in enumerate(row["hidden"])
            if not np.isfinite(hidden.astype(np.float32)).all()
        ],
        "verification_nan_layers": [
            layer for layer, row in enumerate(verification["layers"])
            if not np.isfinite(row["hidden"].astype(np.float32)).all()
        ],
        "verification": {
            "transformer_ms": verification["transformer_ms"],
            "cache_management_ms": sum(verification["prep_ms"]),
            "upload_ms": sum(verification["upload_ms"]),
            "execute_ms": sum(verification["execute_ms"]),
            "download_ms": sum(verification["download_ms"]),
            "per_layer_ms": [
                {
                    "layer": layer,
                    "cache_management_ms": verification["prep_ms"][layer],
                    "upload_ms": verification["upload_ms"][layer],
                    "execute_ms": verification["execute_ms"][layer],
                    "download_ms": verification["download_ms"][layer],
                }
                for layer in range(model.LAYERS)
            ],
        },
    }


def revise_m33(m34, full_verification_ms, head_ms):
    path = ROOT / "benchmarks/m33/m33_results.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    audit = data.setdefault("projection_audit", {})
    audit["m34_full_model_verification_ms"] = full_verification_ms
    audit["m34_full_model_head_ms"] = head_ms
    audit["formula"] = (
        "k*draft_decode_ms + measured_m34_full_model_verification_ms "
        "+ head_calls*measured_m34_head_ms"
    )
    for row in data.get("aggregate", {}).get("projection_scenarios", []):
        k = row.get("candidate_count")
        if not k:
            continue
        draft = float(audit.get("draft_decode_ms", 54.86219757059615))
        emitted = float(row.get("mean_emitted_tokens_per_cycle", 0.0))
        head_calls = float(row.get("mean_head_calls", k + 1))
        cycle_ms = k * draft + full_verification_ms + head_calls * head_ms
        row["projection_cycle_ms_without_unknowns"] = cycle_ms
        row["projected_tokens_per_second"] = (
            emitted / (cycle_ms / 1000.0) if cycle_ms else 0.0
        )
    path.write_text(json.dumps(data, indent=2) + "\n")
    return str(path)


def report(results, metrics_before, metrics_loaded, metrics_after, m33_path):
    all_pass = all(
        case["hidden_exact"]
        and case["logits_exact"]
        and case["kv_exact"]
        and case["prefix_cache_immutable"]
        for case in results
    )
    verification_ms = mean([case["verification"]["transformer_ms"] for case in results])
    head_ms = mean([case["full_head_ms"] for case in results]) / WIDTH
    lines = [
        "# M34 Full-Model Four-Position Verification",
        "",
        f"- Correctness gate: **{'PASS' if all_pass else 'FAIL'}** "
        "(all 28 layers, hidden states, logits, greedy decisions, K/V entries, "
        "and committed-prefix immutability).",
        f"- Shape group: native M31 group {VERIFY_GROUP}, prefix capacity {CAPACITY}, width {WIDTH}.",
        f"- Cases: prefixes {', '.join(str(row['prefix']) for row in results)}; "
        f"candidate tokens are identical for sequential and four-position paths.",
        "",
        "## Measured results",
        "",
        "| Prefix | Full verification ms | Cache prep ms | Upload ms | Execute ms | Download ms | Full heads ms | Early heads |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case in results:
        v = case["verification"]
        lines.append(
            f"| {case['prefix']} | {v['transformer_ms']:.3f} | "
            f"{v['cache_management_ms']:.3f} | {v['upload_ms']:.3f} | "
            f"{v['execute_ms']:.3f} | {v['download_ms']:.3f} | "
            f"{case['full_head_ms']:.3f} | "
            f"{case['early_head_calls']}/{case['full_head_calls']} |"
        )
    lines += [
        "",
        f"- Mean full 28-layer verification: **{verification_ms:.3f} ms**.",
        f"- Mean single vocabulary-head call: **{head_ms:.3f} ms**.",
        f"- CMM before load: {metrics_before['cmm_mib']} MiB; resident: "
        f"{metrics_loaded[-1]['cmm_mib']} MiB; after cleanup: "
        f"{metrics_after['cmm_mib']} MiB.",
        "",
        "## M33 projection revision",
        "",
        f"M33 projections were rewritten using measured M34 full-model verification "
        f"({verification_ms:.3f} ms) and head latency ({head_ms:.3f} ms). "
        "They remain projections, not measured speculative-decoding throughput; "
        "cache management, draft resynchronisation and token integration costs "
        "are still excluded.",
        "",
        f"Updated file: `{m33_path or 'not available'}`.",
        "",
        "## Limitations",
        "",
        "This benchmark validates the compiled four-position transformer graphs "
        "against sequential execution on the accelerator. It does not implement "
        "the speculative decoding loop or establish end-to-end speculative throughput.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefixes", nargs="+", type=int, default=[4])
    parser.add_argument("--output-stem", default="m34_short")
    parser.add_argument("--update-m33", action="store_true")
    parser.add_argument("--coding-prompt", action="store_true")
    args = parser.parse_args()
    runtime = load_runtime()
    model = runtime.Qwen7B()
    model.HIDDEN = runtime.HIDDEN
    model.KV_DIM = runtime.KV_DIM
    model.KV_LEN = runtime.KV_LEN
    model.LAYERS = runtime.LAYERS
    model.BF16 = runtime.BF16
    metrics_before = runtime.system_metrics()
    loaded = []
    try:
        loaded = model.load()
        metrics_loaded = loaded
        if args.coding_prompt:
            prompt_text = model.tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": "You are a Python coding assistant."},
                    {"role": "user", "content": ORIGINAL_CODING_PROMPT},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            prefix_tokens = [
                int(token)
                for token in model.tokenizer.encode(
                    prompt_text, add_special_tokens=False
                )
            ]
            prefixes = [len(prefix_tokens)]
            candidates = ORIGINAL_GENERATED_IDS[:WIDTH]
        else:
            prefixes = args.prefixes
            prefix_tokens = [
                int(model.valid_ids[(100 + index * 137) % len(model.valid_ids)])
                for index in range(max(prefixes))
            ]
            candidates = [
                int(model.valid_ids[(100 + index * 137) % len(model.valid_ids)])
                for index in range(WIDTH)
            ]
        results = []
        for prefix in prefixes:
            snapshot = {"tokens": prefix_tokens}
            results.append(compare_case(
                model, prefix, candidates, snapshot
            ))
        full_verification_ms = mean([
            row["verification"]["transformer_ms"] for row in results
        ])
        head_ms = mean([
            row["full_head_ms"] / WIDTH for row in results
        ])
        m33_path = (
            revise_m33(results, full_verification_ms, head_ms)
            if args.update_m33 else None
        )
        metrics_after_load = runtime.system_metrics()
        payload = {
            "benchmark": "M34 full-model four-position verification",
            "model": str(runtime.MODEL),
            "layers": model.LAYERS,
            "shape_group": VERIFY_GROUP,
            "capacity": CAPACITY,
            "width": WIDTH,
            "prefixes": prefixes,
            "candidates": candidates,
            "prompt": ORIGINAL_CODING_PROMPT if args.coding_prompt else None,
            "prompt_tokens": prefix_tokens,
            "metrics_before": metrics_before,
            "metrics_loaded": metrics_loaded,
            "metrics_after_load": metrics_after_load,
            "results": results,
            "aggregate": {
                "correctness_pass": all(
                    row["hidden_exact"]
                    and row["logits_exact"]
                    and row["kv_exact"]
                    and row["prefix_cache_immutable"]
                    for row in results
                ),
                "mean_full_verification_ms": full_verification_ms,
                "mean_single_head_ms": head_ms,
            },
            "m33_projection_updated": m33_path,
        }
        (OUT / f"{args.output_stem}_results.json").write_text(json.dumps(
            payload, indent=2, default=lambda x: x.item() if hasattr(x, "item") else x
        ) + "\n")
        model.close()
        cleanup = runtime.system_metrics()
        payload["cleanup"] = cleanup
        (OUT / f"{args.output_stem}_results.json").write_text(json.dumps(
            payload, indent=2
        ) + "\n")
        (OUT / f"{args.output_stem.upper()}_REPORT.md").write_text(report(
            results, metrics_before, metrics_loaded, cleanup, m33_path
        ))
        print(json.dumps({
            "correctness_pass": payload["aggregate"]["correctness_pass"],
            "mean_full_verification_ms": full_verification_ms,
            "mean_single_head_ms": head_ms,
            "resident_cmm_mib": metrics_after_load["cmm_mib"],
            "cleanup_cmm_mib": cleanup["cmm_mib"],
            "m33_projection_updated": m33_path,
        }, indent=2))
    finally:
        if model.npu or model.head is not None:
            model.close()
        try:
            runtime._axclrt._finalize_axclrt()
            atexit.unregister(runtime._axclrt._finalize_axclrt)
        except (RuntimeError, ValueError):
            pass
        runtime._axclrt._all_model_instances.clear()
        gc.collect()


if __name__ == "__main__":
    main()
