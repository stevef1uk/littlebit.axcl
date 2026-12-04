import atexit
import gc
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks/m34"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    base = load_module(
        "m41b_base", ROOT / "runtime/qwen05b_m32_persistent_kv.py"
    )
    chain = load_module(
        "m41b_chain", ROOT / "runtime/qwen05b_m32_m41_chain.py"
    )
    m31 = load_module(
        "m41b_m31", ROOT / "runtime/qwen7b_m31_persistent_kv.py"
    )
    m35 = load_module("m41b_m35", OUT / "m35_timing.py")
    helper = load_module("m41b_helper", OUT / "m34b_layer0.py")
    m41 = load_module("m41b_harness", OUT / "m41_speculative.py")
    m41.m32 = base
    runtime = helper.load_runtime()
    tokenizer_probe = m31.AutoTokenizer.from_pretrained(
        m31.MODEL, local_files_only=True
    )
    configurations = (
        ("control_M32_AB", base.Qwen7B, True, False),
        ("B_nozero_rollback", base.Qwen7B, False, False),
        ("A_hidden_chain", chain.Qwen7B, True, True),
        ("AB_hidden_chain_nozero", chain.Qwen7B, False, True),
    )
    result = {
        "benchmark": "M41B draft A/B optimization without shared buffers",
        "shared_mask_index_optimization": False,
        "target_scheduling": {
            "early_head_stop": True,
            "contiguous_kv_commit": True,
        },
        "configurations": {},
    }
    reference_proposals = None
    reference_logits = None
    try:
        for name, draft_factory, zero_suffix, optimized in configurations:
            before = runtime.system_metrics()
            target = m31.Qwen7B()
            target.LAYERS = m31.LAYERS
            target.KV_LEN = m31.KV_LEN
            target.KV_DIM = m31.KV_DIM
            target.BF16 = m31.BF16
            draft = draft_factory()
            draft.LAYERS = base.LAYERS
            draft.HIDDEN = base.HIDDEN
            draft.KV_LEN = base.KV_LEN
            draft.KV_DIM = base.KV_DIM
            draft.BF16 = base.BF16
            try:
                target.load()
                draft.load()
                tokenizer = target.tokenizer
                if tokenizer.get_vocab() != draft.tokenizer.get_vocab():
                    raise RuntimeError("Target and draft tokenizers differ")
                target_valid = target.valid_ids
                draft_valid = draft.valid_ids
                validation_ids = [
                    int(x) for x in tokenizer.encode(
                        m41.prompt_text(
                            tokenizer, m41.PROMPTS["add_numbers"]
                        ),
                        add_special_tokens=False,
                    )
                ]
                validation = m41.validate_rollback(
                    draft, validation_ids, draft_valid,
                    zero_suffix=zero_suffix,
                )
                if not validation["pass"]:
                    raise RuntimeError(
                        f"Rollback correctness failed for {name}: "
                        f"{validation}"
                    )
                baselines = {}
                for prompt_name, prompt in m41.PROMPTS.items():
                    text = m41.prompt_text(tokenizer, prompt)
                    ids = [
                        int(x) for x in tokenizer.encode(
                            text, add_special_tokens=False
                        )
                    ]
                    baselines[prompt_name] = m41.target_greedy(
                        target, ids, target_valid, m41.MAX_NEW_TOKENS
                    )
                match_tokens = baselines["add_numbers"]["token_ids"][:12]
                if not optimized:
                    profile = m41.profile_control_draft(
                        draft, validation_ids, draft_valid
                    )
                    if reference_logits is None:
                        reference_logits = m41.capture_draft_logits(
                            draft, validation_ids, draft_valid,
                            match_tokens,
                        )
                else:
                    profile = m41.profile_optimized_draft(
                        draft, validation_ids, draft_valid
                    )
                    candidate_logits = m41.capture_draft_logits(
                        draft, validation_ids, draft_valid,
                        match_tokens,
                    )
                    if not all(
                        np.array_equal(left, right)
                        for left, right in zip(
                            reference_logits, candidate_logits
                        )
                    ):
                        raise RuntimeError(
                            f"Draft logits mismatch for {name}"
                        )
                config = m41.run_configuration(
                    name, True, True, zero_suffix, target, draft, m35,
                    helper, tokenizer, target_valid, draft_valid, baselines,
                    reference_proposals=reference_proposals,
                )
                config["draft_profile"] = profile
                config["rollback_validation"] = validation
                config["draft_logits_exact"] = True
                if reference_proposals is None:
                    reference_proposals = {
                        prompt_name: [
                            cycle["proposals"]
                            for cycle in value["speculative"]["cycles"]
                        ]
                        for prompt_name, value in config["prompts"].items()
                    }
                result["configurations"][name] = config
            finally:
                draft.close()
                target.close()
                del draft, target
                gc.collect()
                idle = runtime.system_metrics()
                result["configurations"].setdefault(name, {})[
                    "teardown_metrics"
                ] = idle
                if idle["cmm_mib"] != 18:
                    raise RuntimeError(
                        f"Non-idle CMM after {name}: {idle}"
                    )
            if any(
                not item.get("draft_logits_exact", False)
                for item in [result["configurations"][name]]
            ):
                raise RuntimeError(f"Exactness gate failed for {name}")
        result["cleanup"] = runtime.system_metrics()
    finally:
        runtime._axclrt._finalize_axclrt()
        atexit.unregister(runtime._axclrt._finalize_axclrt)
        runtime._axclrt._all_model_instances.clear()
        gc.collect()
    (OUT / "m41b_results.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
