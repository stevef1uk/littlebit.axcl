import argparse
import atexit
import gc
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from runtime.qwen14b_hybrid_cpu import (
    HIDDEN,
    MODEL,
    VOCAB,
    HybridLLM,
    cmm_used,
    system_metrics,
)
from runtime.qwen14b_hybrid_persistent_kv import PersistentHybrid


ROOT = Path(__file__).resolve().parents[1]
PROMPT = (
    "Write a Python function add_numbers(a, b) "
    "that returns their sum. Output only code."
)
LENGTHS = (8, 20, 39)
DECODE_STEPS = 3


def run(mode):
    model = PersistentHybrid() if mode == "persistent" else HybridLLM()
    result_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        model.load_npu()
        messages = [
            {"role": "system", "content": "You are a Python coding assistant."},
            {"role": "user", "content": PROMPT},
        ]
        text = model.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        full_ids = np.asarray(
            model.tokenizer.encode(text, add_special_tokens=False)
        )
        valid_ids = np.array(sorted({
            token_id for token_id in model.tokenizer.get_vocab().values()
            if 0 <= token_id < VOCAB
        }))
        logits = []
        token_ids = []
        metrics = []
        for length in LENGTHS:
            ids = full_ids[:length]
            model.reset()
            metrics_before = system_metrics()
            current = model.prefill(ids)
            case_logits = [np.asarray(current, dtype=np.float32)]
            case_tokens = []
            for _ in range(DECODE_STEPS):
                token = int(valid_ids[np.argmax(current[valid_ids])])
                case_tokens.append(token)
                current = model.decode(token)
                case_logits.append(np.asarray(current, dtype=np.float32))
            logits.append(np.stack(case_logits))
            token_ids.append(case_tokens)
            metrics.append({
                "length": length,
                "before": metrics_before,
                "after": system_metrics(),
                "cmm_mib": cmm_used(),
            })
        logits = np.stack(logits)
        output = ROOT / "benchmarks" / (
            f"kv_compare_{mode}_{result_id}.npz"
        )
        np.savez_compressed(
            output,
            prompt_lengths=np.asarray(LENGTHS, dtype=np.int32),
            logits=logits,
            token_ids=np.asarray(token_ids, dtype=np.int64),
        )
        metadata = output.with_suffix(".json")
        metadata.write_text(json.dumps({
            "mode": mode,
            "prompt_lengths": LENGTHS,
            "decode_steps": DECODE_STEPS,
            "logits_path": str(output),
            "metrics": metrics,
            "resident_npu_layers": len(model.npu),
        }, indent=2))
        print(output)
        print(metadata)
    finally:
        model.close()
        from axengine import _axclrt
        _axclrt._finalize_axclrt()
        atexit.unregister(_axclrt._finalize_axclrt)
        _axclrt._all_model_instances.clear()
        gc.collect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("conventional", "persistent"), required=True)
    args = parser.parse_args()
    run(args.mode)


if __name__ == "__main__":
    main()
