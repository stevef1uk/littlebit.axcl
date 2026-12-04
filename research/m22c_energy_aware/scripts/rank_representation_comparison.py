"""Preparation-only rank/representation comparison specification."""

from __future__ import annotations

import argparse
import json

from guards import fresh_output, guard


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--layers", nargs="+", type=int, default=[5, 6, 42])
    parser.add_argument("--ranks", nargs="+", type=int, default=[1024, 2048, 3712, 4608])
    args = parser.parse_args()
    guard(args, min_mem_gib=2.0)
    out = fresh_output("rank_representation_comparison_plan.json")
    out.write_text(json.dumps({
        "schema": "m22c_rank_representation_plan_v1",
        "layers": args.layers,
        "ranks": args.ranks,
        "comparators": ["float_svd", "binary_factor"],
        "required_metrics": [
            "weight_relative_l2", "activation_weighted_relative_l2",
            "mean_token_relative_l2", "mean_cosine", "storage_bytes", "macs"
        ],
        "constraints": [
            "bounded sampled rows", "no full dense expansion", "no training"
        ],
    }, indent=2))
    print(out)


if __name__ == "__main__":
    main()
