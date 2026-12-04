import atexit
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.qwen7b_persistent_kv import (
    HIDDEN,
    PersistentKVSession,
    Qwen7B,
    _axclrt,
    system_metrics,
)

PROMPT = (
    "Write a complete Python module for a small in-memory task manager. "
    "Include a Task dataclass with id, title, description, priority, "
    "completed and tags fields; a TaskManager class with methods to add, "
    "remove, update, complete, search, filter and sort tasks; validation "
    "for duplicate IDs and invalid priorities; JSON serialization and "
    "deserialization; and a short demonstration in a main block. "
    "Output only executable Python code with clear type hints and docstrings. "
    "Implement every method fully rather than using placeholders."
)


class Timing:
    def __init__(self):
        self.reset()

    def reset(self):
        self.transformer_h2d = 0.0
        self.transformer_d2h = 0.0
        self.transformer_d2d = 0.0
        self.transformer_execute = 0.0
        self.head_h2d = 0.0
        self.head_d2h = 0.0
        self.head_execute = 0.0
        self.transformer_upload_calls = 0
        self.transformer_download_calls = 0
        self.transformer_d2d_calls = 0
        self.transformer_execute_calls = 0
        self.head_upload_calls = 0
        self.head_download_calls = 0
        self.head_execute_calls = 0

    def add(self, field, elapsed):
        setattr(self, field, getattr(self, field) + elapsed)


def install_timing():
    originals = {}
    for method_name, field, call_field in [
        ("upload", "h2d", "upload_calls"),
        ("download", "d2h", "download_calls"),
        ("execute", "execute", "execute_calls"),
        ("copy_cache_slot", "d2d", "d2d_calls"),
    ]:
        original = getattr(PersistentKVSession, method_name)
        originals[method_name] = original

        def timed(self, *args, _original=original, _field=field,
                  _call_field=call_field, **kwargs):
            started = time.perf_counter()
            result = _original(self, *args, **kwargs)
            profiler = getattr(self, "_profiler", None)
            if profiler is not None:
                prefix = "head_" if getattr(self, "_profile_head", False) else "transformer_"
                profiler.add(prefix + _field, time.perf_counter() - started)
                setattr(
                    profiler,
                    prefix + _call_field,
                    getattr(profiler, prefix + _call_field) + 1,
                )
            return result

        setattr(PersistentKVSession, method_name, timed)
    return originals


def restore_timing(originals):
    for name, original in originals.items():
        setattr(PersistentKVSession, name, original)


def main():
    originals = install_timing()
    model = Qwen7B()
    timing = Timing()
    try:
        load_started = time.perf_counter()
        model.load()
        load_seconds = time.perf_counter() - load_started
        for layer in model.npu.values():
            layer._profiler = timing
            layer._profile_head = False
        head = PersistentKVSession(model.head)
        head._profiler = timing
        head._profile_head = True

        text = model.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "You are a Python coding assistant."},
                {"role": "user", "content": PROMPT},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = np.asarray(model.tokenizer.encode(
            text, add_special_tokens=False
        ))

        def profiled_head(hidden):
            hidden = np.ascontiguousarray(hidden.reshape(1, 1, HIDDEN))
            head.upload("input", hidden)
            head.execute(0)
            return np.asarray(head.download("output", 0).reshape(
                152064
            ), dtype=np.float32)

        model.head_run = profiled_head
        model.reset()
        logits = model.prefill(ids)
        timing.reset()
        generated = []
        token_timings = []
        sampling_seconds = 0.0
        total_started = time.perf_counter()
        stop_ids = {model.tokenizer.eos_token_id, 151643, 151645}
        while len(generated) < 80:
            sample_started = time.perf_counter()
            token = int(model.valid_ids[np.argmax(logits[model.valid_ids])])
            sampling_seconds += time.perf_counter() - sample_started
            if token in stop_ids:
                break
            generated.append(token)
            if len(generated) >= 80:
                break
            step_started = time.perf_counter()
            logits = model.decode(token)
            token_timings.append(time.perf_counter() - step_started)
        total_seconds = time.perf_counter() - total_started

        total = float(sum(token_timings))
        transformer = (
            timing.transformer_h2d
            + timing.transformer_d2h
            + timing.transformer_d2d
            + timing.transformer_execute
        )
        head = timing.head_h2d + timing.head_d2h + timing.head_execute
        host_residual = total - transformer - head - sampling_seconds
        result = {
            "prompt_tokens": int(len(ids)),
            "generated_tokens": len(generated),
            "response": model.tokenizer.decode(
                generated, skip_special_tokens=True
            ),
            "load_seconds": load_seconds,
            "decode_total_seconds": total,
            "decode_mean_ms": (total / len(token_timings) * 1000
                               if token_timings else None),
            "decode_tokens_per_second": (
                len(token_timings) / total if total else None
            ),
            "token_latency_ms": [value * 1000 for value in token_timings],
            "timing_seconds": {
                "transformer_execute": timing.transformer_execute,
                "transformer_h2d": timing.transformer_h2d,
                "transformer_d2h": timing.transformer_d2h,
                "persistent_kv_d2d": timing.transformer_d2d,
                "head_execute": timing.head_execute,
                "head_h2d": timing.head_h2d,
                "head_d2h": timing.head_d2h,
                "sampling": sampling_seconds,
                "host_orchestration_residual": host_residual,
                "total_wall_clock": total,
            },
            "timing_calls": {
                "transformer_execute": timing.transformer_execute_calls,
                "transformer_h2d": timing.transformer_upload_calls,
                "transformer_d2h": timing.transformer_download_calls,
                "persistent_kv_d2d": timing.transformer_d2d_calls,
                "head_execute": timing.head_execute_calls,
                "head_h2d": timing.head_upload_calls,
                "head_d2h": timing.head_download_calls,
            },
            "nested_timing": {
                "execute_includes_axcl_context_and_engine_call": True,
                "host_residual_is_total_minus_measured_components": True,
                "explicit_sync_call_available": False,
                "head_run_uses_direct_axcl_buffers": True,
            },
            "metrics_before": system_metrics(),
            "metrics_after": system_metrics(),
            "theoretical_no_host_transfer_seconds_per_token": (
                (timing.transformer_execute + timing.head_execute)
                / len(token_timings) if token_timings else None
            ),
            "theoretical_no_host_transfer_tokens_per_second": (
                len(token_timings)
                / (timing.transformer_execute + timing.head_execute)
                if (token_timings and timing.transformer_execute + timing.head_execute)
                else None
            ),
        }
        out = ROOT / "benchmarks/qwen7b_decode_profile.json"
        out.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
    finally:
        model.close()
        cleanup = system_metrics()
        print(json.dumps({"after_cleanup": cleanup}, indent=2))
        _axclrt._finalize_axclrt()
        atexit.unregister(_axclrt._finalize_axclrt)
        _axclrt._all_model_instances.clear()
        gc.collect()
        restore_timing(originals)


if __name__ == "__main__":
    main()
