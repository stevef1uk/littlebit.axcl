import argparse
import atexit
import gc
import json
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from axengine import _axclrt

import runtime.qwen14b_hybrid_cpu as hybrid_runtime
from runtime.qwen14b_hybrid_cpu import (
    CODING_PROMPTS,
    KV_LEN,
    PREFILL,
    PROMPT,
    RESIDENT_LAYERS,
    HybridLLM,
)
from runtime.qwen14b_hybrid_persistent_kv import PersistentHybrid


ROOT = Path(__file__).resolve().parents[1]
STOP_IDS = {151643, 151645}


def cmm_used():
    for attempt in range(8):
        result = subprocess.run(
            ["/usr/bin/axcl/axcl-smi"],
            capture_output=True,
            text=True,
            check=False,
        )
        output = result.stdout + result.stderr
        match = re.search(r"(\d+)\s*MiB\s*/\s*7040\s*MiB", output)
        if match:
            return int(match.group(1))
        if "already running" in output.lower():
            time.sleep(min(0.1 * (attempt + 1), 0.8))
            continue
        raise RuntimeError(
            f"Unable to parse AXCL CMM usage (exit {result.returncode}): "
            f"{output.strip()}"
        )
    raise RuntimeError("AXCL CMM query remained busy after 8 retries")


hybrid_runtime.cmm_used = cmm_used
system_metrics = hybrid_runtime.system_metrics


def new_model(mode):
    return PersistentHybrid() if mode == "persistent" else HybridLLM()


def sample(logits, valid_ids):
    return int(valid_ids[np.argmax(logits[valid_ids])])


def session_ids(model):
    return tuple(sorted(id(session) for session in model.npu.values()))


def generate(model, prompt, limit, run_id):
    model.reset()
    messages = [
        {"role": "system", "content": "You are a Python coding assistant."},
        {"role": "user", "content": prompt},
    ]
    text = model.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    ids = np.asarray(model.tokenizer.encode(text, add_special_tokens=False))
    before = system_metrics()
    sessions_before = session_ids(model)
    started = time.perf_counter()
    prefill_started = time.perf_counter()
    logits = model.prefill(ids)
    prefill_seconds = time.perf_counter() - prefill_started
    generated = []
    decode_seconds = []
    stop_id = None
    stop_reason = "token_limit"
    ttft = None
    for _ in range(limit):
        token = sample(logits, model.valid_ids)
        if ttft is None:
            ttft = time.perf_counter() - started
        if token in STOP_IDS | {model.tokenizer.eos_token_id}:
            stop_id = token
            stop_reason = "eos"
            break
        generated.append(token)
        if len(generated) == limit:
            break
        decode_started = time.perf_counter()
        logits = model.decode(token)
        decode_seconds.append(time.perf_counter() - decode_started)
    elapsed = time.perf_counter() - started
    sessions_after = session_ids(model)
    after = system_metrics()
    complete_ids = generated + ([stop_id] if stop_id is not None else [])
    response = model.tokenizer.decode(generated, skip_special_tokens=True)
    return {
        "run_id": run_id,
        "prompt": prompt,
        "prompt_tokens": int(len(ids)),
        "generation_limit": limit,
        "response": response,
        "token_ids": generated,
        "complete_token_ids_including_terminator": complete_ids,
        "terminator_token_id": stop_id,
        "stop_reason": stop_reason,
        "likely_truncated_at_token_limit": stop_reason == "token_limit",
        "visible_tokens": len(generated),
        "context_position": model.position,
        "prefill_seconds": prefill_seconds,
        "time_to_first_token_seconds": ttft,
        "decode_seconds": decode_seconds,
        "decode_mean_seconds": (
            float(np.mean(decode_seconds)) if decode_seconds else None
        ),
        "decode_median_seconds": (
            float(np.median(decode_seconds)) if decode_seconds else None
        ),
        "decode_p95_seconds": (
            float(np.percentile(decode_seconds, 95)) if decode_seconds else None
        ),
        "decode_tokens_per_second": (
            float(1.0 / np.mean(decode_seconds)) if decode_seconds else None
        ),
        "generation_wall_seconds": elapsed,
        "end_to_end_visible_tokens_per_second": (
            len(generated) / elapsed if elapsed else None
        ),
        "cmm_mib_before": before["cmm_mib"],
        "cmm_mib_after": after["cmm_mib"],
        "system_metrics_before": before,
        "system_metrics_after": after,
        "resident_layer_count_before": len(sessions_before),
        "resident_layer_count_after": len(sessions_after),
        "resident_sessions_unchanged_during_generation": (
            sessions_before == sessions_after
        ),
    }


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def cleanup(model):
    model.close()
    _axclrt._finalize_axclrt()
    atexit.unregister(_axclrt._finalize_axclrt)
    _axclrt._all_model_instances.clear()
    gc.collect()
    print(f"IDLE_CMM_MIB={cmm_used()}", flush=True)


def run_five(mode, limit):
    model = new_model(mode)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = ROOT / "benchmarks" / f"hybrid_kv_five_{mode}_{stamp}.json"
    try:
        model.load_npu()
        results = []
        for index, prompt in enumerate(CODING_PROMPTS, 1):
            item = generate(model, prompt, limit, f"p{index}")
            results.append(item)
            save_json(path, {
                "mode": mode,
                "created_at": stamp,
                "generation_settings": {
                    "limit": limit,
                    "sampling": "greedy",
                    "system_prompt": "You are a Python coding assistant.",
                },
                "resident_npu_layers": len(model.npu),
                "results": results,
            })
            print(json.dumps({
                "mode": mode,
                "prompt": index,
                "tokens": item["visible_tokens"],
                "stop_reason": item["stop_reason"],
                "decode_mean_seconds": item["decode_mean_seconds"],
                "cmm_mib": item["cmm_mib_after"],
            }), flush=True)
        print(f"RESULT_JSON={path}", flush=True)
    finally:
        cleanup(model)


def make_token_ids(model, length):
    messages = [
        {"role": "system", "content": "You are a Python coding assistant."},
        {"role": "user", "content": PROMPT},
    ]
    text = model.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    base = np.asarray(model.tokenizer.encode(text, add_special_tokens=False))
    repetitions = (length + len(base) - 1) // len(base)
    return np.tile(base, repetitions)[:length]


def run_edge(mode):
    model = new_model(mode)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = ROOT / "benchmarks" / f"hybrid_kv_edge_{mode}_{stamp}"
    selected_logits = {}
    cases = []
    try:
        model.load_npu()
        for length in (8, PREFILL - 1, PREFILL, PREFILL + 1):
            ids = make_token_ids(model, length)
            model.reset()
            started = time.perf_counter()
            logits = model.prefill(ids[:min(length, PREFILL)])
            if length > PREFILL:
                logits = model.decode(int(ids[PREFILL]))
            key = f"prompt_{length}"
            selected_logits[key] = np.asarray(logits, dtype=np.float32)
            cases.append({
                "case": key,
                "input_tokens": length,
                "final_position": model.position,
                "seconds": time.perf_counter() - started,
                "cmm_mib": cmm_used(),
            })

        # Exercise every cache slot through the last supported decode position.
        ids = make_token_ids(model, KV_LEN)
        model.reset()
        started = time.perf_counter()
        logits = model.prefill(ids[:PREFILL])
        selected_logits["long_prefill_128"] = np.asarray(logits, dtype=np.float32)
        checkpoints = {1, 128, 512, KV_LEN - PREFILL}
        for step, token in enumerate(ids[PREFILL:], start=1):
            logits = model.decode(int(token))
            if step in checkpoints:
                selected_logits[f"long_decode_{PREFILL + step - 1}"] = (
                    np.asarray(logits, dtype=np.float32)
                )
        cases.append({
            "case": "maximum_context",
            "input_tokens": KV_LEN,
            "final_position": model.position,
            "decode_steps": KV_LEN - PREFILL,
            "seconds": time.perf_counter() - started,
            "cmm_mib": cmm_used(),
        })

        # A long context followed by a short request must match a fresh short run.
        short_ids = make_token_ids(model, 8)
        model.reset()
        reset_logits = model.prefill(short_ids)
        selected_logits["short_after_max_context"] = np.asarray(
            reset_logits, dtype=np.float32
        )
        reset_matches_fresh = np.array_equal(
            selected_logits["prompt_8"], selected_logits["short_after_max_context"]
        )
        cases.append({
            "case": "short_after_max_context",
            "input_tokens": len(short_ids),
            "final_position": model.position,
            "cmm_mib": cmm_used(),
        })
        logits_path = path.with_suffix(".npz")
        np.savez_compressed(
            logits_path,
            **selected_logits,
        )
        result = {
            "mode": mode,
            "created_at": stamp,
            "maximum_supported_context_tokens": KV_LEN,
            "prefill_boundary_tokens": PREFILL,
            "resident_npu_layers": len(model.npu),
            "logits_path": str(logits_path),
            "logits_keys": sorted(selected_logits),
            "short_cache_reset_logits_match_fresh": bool(reset_matches_fresh),
            "cases": cases,
            "system_metrics_after": system_metrics(),
        }
        save_json(path.with_suffix(".json"), result)
        print(f"RESULT_JSON={path.with_suffix('.json')}", flush=True)
        print(f"LOGITS_NPZ={logits_path}", flush=True)
    finally:
        cleanup(model)


def run_sustained(mode, seconds, limit):
    model = new_model(mode)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = ROOT / "benchmarks" / f"hybrid_kv_sustained_{mode}_{stamp}.json"
    results = []
    started = None
    next_id = 1
    try:
        model.load_npu()
        started = time.perf_counter()
        while time.perf_counter() - started < seconds:
            item = generate(model, PROMPT, limit, f"run{next_id}")
            results.append(item)
            snapshot = {
                "mode": mode,
                "created_at": stamp,
                "requested_duration_seconds": seconds,
                "elapsed_seconds": time.perf_counter() - started,
                "generation_limit": limit,
                "resident_npu_layers": len(model.npu),
                "results": results,
            }
            save_json(path, snapshot)
            print(json.dumps({
                "run": next_id,
                "elapsed_seconds": round(snapshot["elapsed_seconds"], 1),
                "tokens": item["visible_tokens"],
                "stop_reason": item["stop_reason"],
                "decode_mean_seconds": item["decode_mean_seconds"],
                "decode_p95_seconds": item["decode_p95_seconds"],
                "cmm_mib": item["cmm_mib_after"],
                "cpu_temp_c": item["system_metrics_after"]["cpu_temperatures_c"],
                "npu_temp_c": item["system_metrics_after"]["npu_temperature_c"],
                "throttling": item["system_metrics_after"]["throttling"],
            }), flush=True)
            if item["cmm_mib_after"] != item["cmm_mib_before"]:
                raise RuntimeError("CMM changed during sustained inference")
            if not item["resident_sessions_unchanged_during_generation"]:
                raise RuntimeError("NPU session identity changed during generation")
            throttling = item["system_metrics_after"]["throttling"]
            if throttling and throttling != "throttled=0x0":
                raise RuntimeError(f"Thermal/power throttling detected: {throttling}")
            if max(item["system_metrics_after"]["cpu_temperatures_c"].values()) >= 80:
                raise RuntimeError("CPU thermal stop threshold reached")
            npu_temp = item["system_metrics_after"]["npu_temperature_c"]
            if npu_temp is not None and npu_temp >= 80:
                raise RuntimeError("NPU thermal stop threshold reached")
            if item["system_metrics_after"]["ram_available_mib"] < 512:
                raise RuntimeError("Available host RAM fell below 512 MiB")
            next_id += 1
        latencies = [
            latency
            for result in results
            for latency in result["decode_seconds"]
        ]
        split = max(1, len(latencies) // 4)
        snapshot["actual_elapsed_seconds"] = time.perf_counter() - started
        snapshot["summary"] = {
            "completed_runs": len(results),
            "visible_tokens": sum(item["visible_tokens"] for item in results),
            "decode_steps": len(latencies),
            "decode_mean_seconds": (
                float(np.mean(latencies)) if latencies else None
            ),
            "decode_median_seconds": (
                float(np.median(latencies)) if latencies else None
            ),
            "decode_p95_seconds": (
                float(np.percentile(latencies, 95)) if latencies else None
            ),
            "decode_tokens_per_second": (
                len(latencies) / sum(latencies) if latencies else None
            ),
            "visible_tokens_per_second_wall": (
                sum(item["visible_tokens"] for item in results)
                / snapshot["actual_elapsed_seconds"]
            ),
            "first_quarter_decode_mean_seconds": (
                float(np.mean(latencies[:split])) if latencies else None
            ),
            "last_quarter_decode_mean_seconds": (
                float(np.mean(latencies[-split:])) if latencies else None
            ),
            "all_cmm_readings_mib": sorted({
                metric
                for item in results
                for metric in (
                    item["cmm_mib_before"], item["cmm_mib_after"]
                )
            }),
            "all_generation_session_sets_unchanged": all(
                item["resident_sessions_unchanged_during_generation"]
                for item in results
            ),
            "maximum_cpu_temperature_c": max(
                max(item["system_metrics_after"]["cpu_temperatures_c"].values())
                for item in results
            ),
            "maximum_npu_temperature_c": max(
                item["system_metrics_after"]["npu_temperature_c"] or 0
                for item in results
            ),
            "throttling_states": sorted({
                item["system_metrics_after"]["throttling"]
                for item in results
            }),
            "minimum_ram_available_mib": min(
                item["system_metrics_after"]["ram_available_mib"]
                for item in results
            ),
            "swap_used_mib_range": [
                min(
                    item["system_metrics_after"]["swap_used_mib"]
                    for item in results
                ),
                max(
                    item["system_metrics_after"]["swap_used_mib"]
                    for item in results
                ),
            ],
        }
        snapshot["system_metrics_final"] = system_metrics()
        save_json(path, snapshot)
        print(f"RESULT_JSON={path}", flush=True)
    finally:
        cleanup(model)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("conventional", "persistent"), required=True)
    parser.add_argument(
        "--suite", choices=("five", "edge", "sustained"), required=True
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--duration-seconds", type=int, default=1800)
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= KV_LEN:
        parser.error("--max-new-tokens must be within context capacity")
    if args.suite == "five":
        run_five(args.mode, args.max_new_tokens)
    elif args.suite == "edge":
        run_edge(args.mode)
    else:
        run_sustained(args.mode, args.duration_seconds, args.max_new_tokens)


if __name__ == "__main__":
    main()
