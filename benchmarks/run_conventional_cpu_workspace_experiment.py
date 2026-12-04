import argparse
import atexit
import gc
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from axengine import _axclrt

from runtime.cpu_head_int4_workspace import CPUHeadINT4Workspace
from runtime.cpu_transformer_int4_workspace import CPUTransformerINT4Workspace
from runtime.qwen14b_hybrid_cpu import PROMPT, system_metrics
from runtime.qwen14b_hybrid_persistent_kv import PersistentHybrid

ROOT = Path(__file__).resolve().parents[1]


class WorkspacePersistentHybrid(PersistentHybrid):
    def __init__(self, threads=2):
        from runtime.qwen14b_hybrid_cpu import (
            AutoTokenizer, BF16, HIDDEN, KV_DIM, KV_LEN, LAYERS,
            MODEL, RESIDENT_LAYERS, VOCAB,
        )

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
            CPUTransformerINT4Workspace(
                layer, max_positions=KV_LEN, threads=threads
            )
            for layer in range(RESIDENT_LAYERS, LAYERS)
        ]
        self.head = CPUHeadINT4Workspace(threads=threads)
        self.k = np.zeros((RESIDENT_LAYERS, 1, KV_LEN, KV_DIM), dtype=BF16)
        self.v = np.zeros_like(self.k)
        self.position = 0


def instrument_cpu(model, stats):
    for layer in model.cpu:
        original_step = layer.step

        def timed_step(*args, _original=original_step, _layer=layer):
            started = time.perf_counter()
            result = _original(*args)
            elapsed = (time.perf_counter() - started) * 1000.0
            layer_timing = getattr(_layer, "last_timing_ms", {})
            stats["cpu_step_ms"] += elapsed
            stats["cpu_attention_ms"] += layer_timing.get(
                "attention_ms", 0.0
            )
            stats["cpu_mlp_ms"] += layer_timing.get("mlp_ms", 0.0)
            stats["cpu_matvec_ms"] += layer_timing.get(
                "matvec_ms", 0.0
            )
            return result

        layer.step = timed_step

    original_head = model.head.run

    def timed_head(*args):
        started = time.perf_counter()
        result = original_head(*args)
        stats["head_ms"] += (time.perf_counter() - started) * 1000.0
        return result

    model.head.run = timed_head

    original_prefill = model.prefill

    def timed_prefill(*args):
        result = original_prefill(*args)
        for key in stats:
            stats[key] = 0.0
        return result

    model.prefill = timed_prefill


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("control", "workspace"), required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2, 4), required=True)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()

    model = (
        PersistentHybrid(threads=args.threads)
        if args.variant == "control"
        else WorkspacePersistentHybrid(threads=args.threads)
    )
    stats = {
        "cpu_step_ms": 0.0,
        "cpu_attention_ms": 0.0,
        "cpu_mlp_ms": 0.0,
        "cpu_matvec_ms": 0.0,
        "head_ms": 0.0,
    }
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    before = system_metrics()
    try:
        load_started = time.perf_counter()
        model.load_npu()
        load_ms = (time.perf_counter() - load_started) * 1000.0
        instrument_cpu(model, stats)
        started = time.perf_counter()
        tokens = model.generate(
            PROMPT, args.max_new_tokens,
            f"conventional_cpu_{args.variant}_t{args.threads}_{run_id}",
        )
        wall_ms = (time.perf_counter() - started) * 1000.0
        after = system_metrics()
    finally:
        model.close()
        cleanup = system_metrics()
        _axclrt._finalize_axclrt()
        atexit.unregister(_axclrt._finalize_axclrt)
        _axclrt._all_model_instances.clear()
        gc.collect()

    raw_path = ROOT / "benchmarks" / (
        f"qwen14b_hybrid_cpu_runconventional_cpu_{args.variant}_"
        f"t{args.threads}_{run_id}.json"
    )
    raw = json.loads(raw_path.read_text())
    args.result.write_text(json.dumps({
        "experiment": "conventional_cpu_workspace",
        "variant": args.variant,
        "threads": args.threads,
        "prompt": PROMPT,
        "max_new_tokens": args.max_new_tokens,
        "tokens": tokens,
        "load_ms": load_ms,
        "wall_ms": wall_ms,
        "resource_snapshots": {
            "before": before,
            "loaded": after,
            "after_cleanup": cleanup,
        },
        "timings_ms": stats,
        "raw_result": str(raw_path),
        "raw": raw,
    }, indent=2) + "\n")
    print(args.result)


if __name__ == "__main__":
    main()
