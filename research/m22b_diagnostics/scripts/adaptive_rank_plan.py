#!/usr/bin/env python3
"""Emit storage/MAC tables for fixed-total and fallback rank proposals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from guards import execute_guard, output_path


def branch_bytes(out_features, in_features, rank):
    return rank * (out_features + in_features) // 8 + 4 * (out_features + in_features + 2 * rank)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--execute", action="store_true", help="required to write a new plan")
    args = p.parse_args()
    execute_guard(args, min_mem_gib=1.0)
    rows = []
    for layer in range(1, 48):
        for gate_rank, up_rank in ((3712, 3712), (4608, 2816), (2816, 4608), (3072, 4352), (4352, 3072)):
            storage = branch_bytes(13824, 5120, gate_rank) + branch_bytes(13824, 5120, up_rank)
            macs = gate_rank * (5120 + 13824) + up_rank * (5120 + 13824)
            rows.append({"layer": layer, "gate_rank": gate_rank, "up_rank": up_rank,
                         "combined_rank": gate_rank + up_rank, "factor_storage_bytes": storage,
                         "factor_macs_both_branches": macs, "alignment": "rank multiples of 32"})
    rows.extend([
        {"proposal": "dense_int4_fallback", "layer_payload_mib_approx": 37.97,
         "factor_storage_bytes": None, "factor_macs_both_branches": None,
         "alignment": "G32 down layout; AX8850 execution unverified"},
        {"proposal": "higher_rank_control", "rank": 4608,
         "factor_storage_bytes": branch_bytes(13824, 5120, 4608) * 2,
         "factor_macs_both_branches": 4608 * (5120 + 13824) * 2,
         "alignment": "rank multiple of 32"},
    ])
    out = output_path("adaptive_rank_plan.json")
    out.write_text(json.dumps({"schema": "m22b_adaptive_rank_plan_v1", "rows": rows,
                               "note": "storage excludes archive metadata and uses four FP32 scale vectors per branch"}, indent=2))
    print(out)


if __name__ == "__main__":
    main()
