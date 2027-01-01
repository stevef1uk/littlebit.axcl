#!/usr/bin/env python3
"""Execute one checkpoint-backed Qwen3 layer locally."""

import argparse
import pathlib

import numpy as np

from qwen3_checkpoint_demo import Checkpoint
from qwen3_layer import execute_layer, load_layer_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=pathlib.Path)
    parser.add_argument("driver", type=pathlib.Path)
    parser.add_argument("--tokens", nargs="+", type=int, default=[151644, 872, 198])
    parser.add_argument("--position-start", type=int, default=0)
    parser.add_argument("--mask-last-key", action="store_true")
    parser.add_argument("--mode", choices=("reference", "worker", "both"), default="worker")
    args = parser.parse_args()
    if not 1 <= len(args.tokens) <= 4:
        parser.error("this demo accepts one to four tokens")
    checkpoint = Checkpoint(args.checkpoint)
    weights = load_layer_weights(checkpoint)
    positions = list(range(args.position_start, args.position_start + len(args.tokens)))
    key_valid = [True] * len(args.tokens)
    if args.mask_last_key:
        key_valid[-1] = False
    result, _stages, selected, _routes, fields, counts, timings = execute_layer(
        checkpoint, args.driver, args.tokens, positions, key_valid, weights, mode=args.mode
    )
    print(f"tokens={args.tokens} positions={positions} key_valid={key_valid}")
    print(f"selected_experts={selected}")
    print(f"planned_worker_route_counts={counts}")
    print(f"output_shape={result.shape} output_max_abs={float(np.max(np.abs(result))):.9g}")
    for key, value in timings.items():
        print(f"{key}_seconds={value:.9f}")
    for key in ("reference_seconds", "four_worker_seconds", "sent_bytes", "received_bytes",
                "encode_send_seconds", "collect_seconds", "shutdown_seconds"):
        print(f"moe_{key}={fields[key][0]}")


if __name__ == "__main__":
    main()
