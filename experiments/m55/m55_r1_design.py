"""M55-R1: Analytical budget-matched design for S + UV^T structured residual operators."""
import argparse
import json
import math
from pathlib import Path

from m55_0_feasibility import ALIGN, GROUP, N_IN, N_MID, align, int4_storage_bytes

BUDGETS_MIB = (35.0, 42.0, 46.9)
DENSE_PARAMS = 3 * N_IN * N_MID
DENSE_BYTES = 3 * int4_storage_bytes(N_MID, N_IN)


def low_rank_bytes(rows, cols, rank):
    if rank <= 0:
        return 0
    return int4_storage_bytes(rows, rank) + int4_storage_bytes(rank, cols)


def low_rank_mlp_bytes(rank):
    return 2 * low_rank_bytes(N_MID, N_IN, rank) + low_rank_bytes(N_IN, N_MID, rank)


def low_rank_mlp_macs(rank):
    return 3 * rank * (N_IN + N_MID)


def block_diag_spec(k_blocks):
    """Return exact padded block dimensions and storage for 1-stage K-block diagonal."""
    in_b = math.ceil((N_IN / k_blocks) / GROUP) * GROUP
    out_b = math.ceil((N_MID / k_blocks) / GROUP) * GROUP
    # Note: for k_blocks in (4, 8, 16) when cols % GROUP != 0, int4_storage_bytes handles row-group/G128
    # To keep G128 exact without padding where exact divisors exist:
    if N_IN % k_blocks == 0 and N_MID % k_blocks == 0:
        in_b = N_IN // k_blocks
        out_b = N_MID // k_blocks
    n_in_pad = k_blocks * in_b
    n_mid_pad = k_blocks * out_b
    b_gu = k_blocks * int4_storage_bytes(out_b, in_b)
    b_d = k_blocks * int4_storage_bytes(in_b, out_b)
    params = 3 * k_blocks * in_b * out_b
    return {
        "k_blocks": k_blocks,
        "in_b": in_b,
        "out_b": out_b,
        "n_in_pad": n_in_pad,
        "n_mid_pad": n_mid_pad,
        "storage_bytes": 2 * b_gu + b_d,
        "params": params,
        "macs": params,
    }


def perm_index_bytes():
    # uint16 input + output permutation indices for 3 projections, 64-byte aligned
    return 3 * (align(N_IN * 2) + align(N_MID * 2))


def max_rank_for_budget(remaining_bytes, step=64):
    best_r = 0
    for r in range(step, 4096 + step, step):
        if low_rank_mlp_bytes(r) <= remaining_bytes:
            best_r = r
        else:
            break
    return best_r


def build_design():
    configs = []
    for budget_mib in BUDGETS_MIB:
        budget_bytes = int(budget_mib * 2**20)
        # A: Ordinary low-rank
        r_a = max_rank_for_budget(budget_bytes, step=64)
        bytes_a = low_rank_mlp_bytes(r_a)
        macs_a = low_rank_mlp_macs(r_a)
        configs.append({
            "budget_mib": budget_mib,
            "family": "A_low_rank",
            "name": f"A_lr_b{budget_mib:g}_r{r_a}",
            "k_blocks": 0,
            "structured_share": 0.0,
            "rank": r_a,
            "permuted": False,
            "reverse_order": False,
            "storage_bytes": bytes_a,
            "storage_mib": bytes_a / 2**20,
            "payload_reduction": 1.0 - bytes_a / DENSE_BYTES,
            "macs_per_token": macs_a,
            "mac_ratio_vs_dense": macs_a / DENSE_PARAMS,
            "eligible": bytes_a <= budget_bytes and macs_a <= DENSE_PARAMS and r_a > 0,
        })

        # B, C, D: Structured block-diagonal (K in {16, 8, 5, 4} covering ~15%, ~30%, ~45-55%) + low-rank
        for k_blocks in (16, 8, 5, 4):
            s_spec = block_diag_spec(k_blocks)
            share = s_spec["storage_bytes"] / budget_bytes
            if share > 0.72:
                continue
            for family, permuted, reverse in (
                ("B_struct_plus_lr", False, False),
                ("C_perm_struct_plus_lr", True, False),
                ("D_lr_plus_struct", False, True),
            ):
                p_bytes = perm_index_bytes() if permuted else 0
                rem = budget_bytes - s_spec["storage_bytes"] - p_bytes
                r = max_rank_for_budget(rem, step=64)
                total_bytes = s_spec["storage_bytes"] + p_bytes + low_rank_mlp_bytes(r)
                total_macs = s_spec["macs"] + low_rank_mlp_macs(r)
                configs.append({
                    "budget_mib": budget_mib,
                    "family": family,
                    "name": f"{family}_b{budget_mib:g}_k{k_blocks}_r{r}",
                    "k_blocks": k_blocks,
                    "block_shape_gu": [s_spec["out_b"], s_spec["in_b"]],
                    "structured_bytes": s_spec["storage_bytes"],
                    "perm_bytes": p_bytes,
                    "structured_share": share,
                    "rank": r,
                    "permuted": permuted,
                    "reverse_order": reverse,
                    "storage_bytes": total_bytes,
                    "storage_mib": total_bytes / 2**20,
                    "payload_reduction": 1.0 - total_bytes / DENSE_BYTES,
                    "macs_per_token": total_macs,
                    "mac_ratio_vs_dense": total_macs / DENSE_PARAMS,
                    "eligible": total_bytes <= budget_bytes and total_macs <= DENSE_PARAMS and r > 0,
                })
    return {
        "dense_bytes": DENSE_BYTES,
        "dense_mib": DENSE_BYTES / 2**20,
        "dense_macs": DENSE_PARAMS,
        "configs": configs,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("experiments/m55/m55_r1_design.json"))
    args = parser.parse_args()
    design = build_design()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(design, indent=2))
    for c in design["configs"]:
        print(
            f"{c['name']:36s} | {c['storage_mib']:5.2f} MiB (S={c['structured_share']*100:4.1f}%) | "
            f"r={c['rank']:4d} | {c['macs_per_token']/1e6:6.2f} MMACs ({c['mac_ratio_vs_dense']:.2f}x) | ok={c['eligible']}"
        )


if __name__ == "__main__":
    main()
