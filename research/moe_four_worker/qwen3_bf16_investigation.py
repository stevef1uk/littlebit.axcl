#!/usr/bin/env python3
"""Characterize CPU BF16 against FP32 on identical checkpoint-backed inputs."""

import argparse
import pathlib

import numpy as np
import torch
import transformers

from qwen3_checkpoint_demo import Checkpoint
from qwen3_layer_validation import trusted_embeddings
from qwen3_multilayer_validation import trusted_run


def metrics(actual, expected):
    a = actual.detach().float().cpu().numpy()
    b = expected.detach().float().cpu().numpy()
    difference = np.abs(a - b)
    relative = difference / np.maximum(np.abs(b), np.finfo(np.float32).tiny)
    return {
        "max_abs": float(np.max(difference)),
        "max_relative": float(np.max(relative)),
        "rms": float(np.sqrt(np.mean(difference.astype(np.float64) ** 2))),
        "different_elements": int(np.count_nonzero(difference)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=pathlib.Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoint = Checkpoint(args.checkpoint)
    tokens = [151644, 872, 198]
    positions = [17, 18, 19]
    valid = [True, True, True]
    reference = trusted_embeddings(checkpoint, tokens).unsqueeze(0).to(torch.bfloat16)
    print(f"reference=transformers-{transformers.__version__} torch-{torch.__version__} CPU")
    for layer in range(3):
        bf16, bf16_stages, bf16_selection, _, bf16_cache = trusted_run(
            checkpoint, layer, reference, positions, valid, torch.bfloat16
        )
        fp32, fp32_stages, fp32_selection, _, _ = trusted_run(
            checkpoint, layer, reference.float(), positions, valid, torch.float32
        )
        print(f"layer={layer} same_input=True")
        for name in (
            "input_norm", "q_proj", "k_proj", "v_proj", "q_norm", "k_norm",
            "attention_probabilities", "attention_context", "attention_output",
            "attention_residual", "post_norm", "router_logits",
        ):
            actual = bf16_stages[name]
            expected = fp32_stages[name].to(torch.bfloat16)
            print(f"layer={layer} stage={name} dtype={actual.dtype} "
                  f"bf16_vs_rounded_fp32={metrics(actual, expected)}")
        print(f"layer={layer} output_bf16_vs_rounded_fp32={metrics(bf16, fp32.to(torch.bfloat16))}")
        print(f"layer={layer} bf16_cached_vs_full={metrics(bf16_cache, bf16)}")
        for token, (a, b) in enumerate(zip(bf16_selection, fp32_selection)):
            if set(a) != set(b):
                bf16_logits = bf16_stages["router_logits"].reshape(len(tokens), -1)[token].float()
                fp32_logits = fp32_stages["router_logits"].reshape(len(tokens), -1)[token].float()
                candidates = sorted(set(a) | set(b))
                print(f"layer={layer} token={token} bf16_selected={a} fp32_selected={b} "
                      f"candidate_logits={[(i, float(bf16_logits[i]), float(fp32_logits[i])) for i in candidates]}")
        reference = bf16


if __name__ == "__main__":
    main()
