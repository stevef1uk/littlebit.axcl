"""M55-0: Analytical feasibility gate for structured 14B MLP operators."""
import argparse
import json
import math
from pathlib import Path

N_IN = 5120
N_MID = 13824
GROUP = 128
ALIGN = 64
DENSE_PARAMS_PER_MAT = N_IN * N_MID  # 70,778,880
DENSE_MLP_PARAMS = 3 * DENSE_PARAMS_PER_MAT  # 212,336,640


def align(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def int4_storage_bytes(rows, cols, group=GROUP):
    """Exact INT4 storage with FP16 scales and 64-byte alignment."""
    eff_group = min(cols, group)
    groups_per_row = math.ceil(cols / eff_group)
    padded_cols = groups_per_row * eff_group if cols >= group else cols
    payload = align((rows * padded_cols + 1) // 2)
    scales = align(rows * groups_per_row * 2)
    header = ALIGN
    return payload + scales + header


def dense_baseline():
    mat_bytes = int4_storage_bytes(N_MID, N_IN)
    total_bytes = 3 * mat_bytes
    return {
        "name": "dense_int4_g128",
        "params": DENSE_MLP_PARAMS,
        "storage_bytes": total_bytes,
        "storage_mib": total_bytes / 2**20,
        "macs_per_token": DENSE_MLP_PARAMS,
        "sequential_matmul_depth": 3,
        "hardware_support": "Demonstrated (Pulsar2 S4 llm_build/llm_build2)",
    }


def kronecker_candidates():
    configs = [
        ("kron_128x128", 108, 40, 128, 128),
        ("kron_64x64", 216, 80, 64, 64),
        ("kron_256x256", 54, 20, 256, 256),
    ]
    rows = []
    dense_bytes = 3 * int4_storage_bytes(N_MID, N_IN)
    for label, m1, n1, m2, n2 in configs:
        assert m1 * m2 == N_MID and n1 * n2 == N_IN
        for terms in (1, 2, 4, 8, 16, 32, 64):
            # Gate/Up: A is (m1, n1), B is (m2, n2). Down: A is (n1, m1), B is (n2, m2).
            params_gu = terms * (m1 * n1 + m2 * n2)
            params_d = terms * (n1 * m1 + n2 * m2)
            total_params = 2 * params_gu + params_d
            bytes_gu = terms * (int4_storage_bytes(m1, n1) + int4_storage_bytes(m2, n2))
            bytes_d = terms * (int4_storage_bytes(n1, m1) + int4_storage_bytes(n2, m2))
            total_bytes = 2 * bytes_gu + bytes_d
            # Optimal contraction order for Gate/Up: X(n1,n2) @ B^T(n2,m2) -> Z(n1,m2), then A(m1,n1) @ Z(n1,m2)
            macs_gu_opt1 = terms * (n1 * n2 * m2 + m1 * n1 * m2)
            macs_gu_opt2 = terms * (m1 * n1 * n2 + m1 * n2 * m2)
            macs_gu = min(macs_gu_opt1, macs_gu_opt2)
            # Down: X(m1,m2) -> A^T(n1,m1) @ X(m1,m2) -> Z(n1,m2), then Z(n1,m2) @ B(m2,n2)
            macs_d_opt1 = terms * (n1 * m1 * m2 + n1 * m2 * n2)
            macs_d_opt2 = terms * (m1 * m2 * n2 + n1 * m1 * n2)
            macs_d = min(macs_d_opt1, macs_d_opt2)
            total_macs = 2 * macs_gu + macs_d
            reduction = 1.0 - total_bytes / dense_bytes
            mac_ratio = total_macs / DENSE_MLP_PARAMS
            pass_gate1 = reduction >= 0.55
            pass_gate2 = mac_ratio <= 1.25
            rows.append({
                "family": "M55A_kronecker",
                "name": f"{label}_t{terms}",
                "factor_A": [m1, n1],
                "factor_B": [m2, n2],
                "terms": terms,
                "params": total_params,
                "storage_bytes": total_bytes,
                "storage_mib": total_bytes / 2**20,
                "payload_reduction": reduction,
                "macs_per_token": total_macs,
                "mac_ratio_vs_dense": mac_ratio,
                "intermediate_elements": terms * max(n1 * m2, n1 * n2),
                "sequential_ops_per_mlp": 6,  # 2 per proj (gate+up parallelizable -> 4 sequential)
                "num_matmuls": 6 * terms,
                "materializes_dense": False,
                "hardware_support": "Hypothetical (batched small MatMuls + reshape + sum; MatMul supported, Kronecker dispatch untested)",
                "gate1_payload_55pct": pass_gate1,
                "gate2_compute_credible": pass_gate2,
                "screen_eligible": pass_gate1 and pass_gate2,
            })
    return rows


def block_diagonal_candidates():
    rows = []
    dense_bytes = 3 * int4_storage_bytes(N_MID, N_IN)
    for b in (128, 256, 512, 1024):
        for stages in (2, 3):
            # Rectangular handling: pad N_MID to multiple of b, and N_IN has k_in blocks of width b
            # Stage 1 maps N_IN -> N_PAD using k_blocks = N_IN // b rectangular blocks of (pad_mid // k_blocks, b)
            # Wait: for b=1024, k_blocks=5, 13824/5 = 2764.8 -> pad to 2816*5 = 14080 (G128 aligned)
            k_in = N_IN // b
            # Align per-block output dim to b (all b >= 128 are multiples of GROUP)
            out_per_block = math.ceil((N_MID / k_in) / b) * b
            n_pad = k_in * out_per_block
            k_mid = n_pad // b

            # Gate/Up: 1st stage (k_in blocks of out_per_block x b), (stages-1) stages of (k_mid blocks of b x b)
            p_gu = k_in * out_per_block * b + (stages - 1) * k_mid * b * b
            b_gu = k_in * int4_storage_bytes(out_per_block, b) + (stages - 1) * k_mid * int4_storage_bytes(b, b)

            # Down: (stages-1) stages of (k_mid blocks of b x b), final stage (k_in blocks of b x out_per_block)
            p_d = (stages - 1) * k_mid * b * b + k_in * b * out_per_block
            b_d = (stages - 1) * k_mid * int4_storage_bytes(b, b) + k_in * int4_storage_bytes(b, out_per_block)

            total_params = 2 * p_gu + p_d
            total_bytes = 2 * b_gu + b_d
            total_macs = total_params
            reduction = 1.0 - total_bytes / dense_bytes
            mac_ratio = total_macs / DENSE_MLP_PARAMS
            pass_gate1 = reduction >= 0.55
            pass_gate2 = mac_ratio <= 1.25 and stages <= 3
            rows.append({
                "family": "M55B_block_diagonal",
                "name": f"blockdiag_b{b}_s{stages}",
                "block_width": b,
                "stages": stages,
                "n_pad": n_pad,
                "params": total_params,
                "storage_bytes": total_bytes,
                "storage_mib": total_bytes / 2**20,
                "payload_reduction": reduction,
                "macs_per_token": total_macs,
                "mac_ratio_vs_dense": mac_ratio,
                "intermediate_elements": n_pad,
                "sequential_ops_per_mlp": 2 * stages,
                "num_matmuls": 2 * (k_in + (stages - 1) * k_mid) + ((stages - 1) * k_mid + k_in),
                "materializes_dense": False,
                "hardware_support": "Hypothetical (batched block MatMul + channel permutation; MatMul supported, permutation overhead untested)",
                "gate1_payload_55pct": pass_gate1,
                "gate2_compute_credible": pass_gate2,
                "screen_eligible": pass_gate1 and pass_gate2,
            })
    return rows


def butterfly_candidates():
    rows = []
    dense_bytes = 3 * int4_storage_bytes(N_MID, N_IN)
    # 1. Scalar butterfly on N_pad = 16384 (2^14)
    n_pow2 = 16384
    stages_scalar = 14
    # Each stage: 2 weights per output element (butterfly pair)
    params_scalar = 3 * stages_scalar * 2 * n_pow2
    # Cannot use INT4 G128 efficiently on 2x2 sparse butterflies; even at 4-bit + FP16 per-stage scale
    bytes_scalar = 3 * stages_scalar * align(n_pow2)
    rows.append({
        "family": "M55C_butterfly",
        "name": "scalar_butterfly_16384",
        "n_pad": n_pow2,
        "stages": stages_scalar,
        "params": params_scalar,
        "storage_bytes": bytes_scalar,
        "storage_mib": bytes_scalar / 2**20,
        "payload_reduction": 1.0 - bytes_scalar / dense_bytes,
        "macs_per_token": params_scalar,
        "mac_ratio_vs_dense": params_scalar / DENSE_MLP_PARAMS,
        "intermediate_elements": n_pow2,
        "sequential_ops_per_mlp": 2 * stages_scalar,
        "num_matmuls": 0,
        "materializes_dense": False,
        "hardware_support": "Unsupported (14 sequential sparse gather/scatter stages per proj; no native AX8850 scalar sparse op)",
        "gate1_payload_55pct": True,
        "gate2_compute_credible": False,
        "screen_eligible": False,
    })

    # 2. Block-butterfly (Monarch / radix-r block butterfly) with dense blocks b in {128, 256}
    # For N_pad = 16384 = 128 * 128 (2-stage b=128) or N_pad = 16384 = 64 * 256 (2-stage b=256)
    for b, stages in ((128, 2), (128, 3), (256, 2)):
        n_pad = 16384
        k = n_pad // b
        # Stage 1 for Gate/Up: map N_IN (5120) -> N_PAD (16384) via k_in blocks, or pad input to 16384 (wasteful)
        # Better: N_IN = 5120 = 40 * 128 (or 20 * 256). Stage 1 maps 5120 -> N_PAD (16384 = 40 * 410 -> pad to 40*512=20480? No, 13824 is closer!)
        # Actually, butterfly with N_PAD = 16384 and radix r=4 (4x4 block butterflies of size b) or 2-stage Monarch on 16384:
        # With input 5120 padded to 16384? No, input 5120 has 40 blocks of 128; mapping 5120 -> 16384 with 40 blocks of (128 -> 512) gives 20480, or 32 blocks of (160 -> 512) gives 16384.
        # Let's use exact block-butterfly on 16384 with input slice 5120 (first stage only reads 5120 active inputs):
        # Active MACs in stage 1 = (5120 / n_pad) * k * b * b = 5120 * b.
        # Subsequent stages on 16384: k * b * b = 16384 * b.
        p_gu = N_IN * b + (stages - 1) * n_pad * b
        b_gu = (N_IN // b) * int4_storage_bytes(b, b) + (stages - 1) * k * int4_storage_bytes(b, b)
        # Wait: if stage 1 only has N_IN // b blocks of size b x b, its output is only N_IN (5120), not 16384!
        # To expand 5120 -> 16384, stage 1 needs (N_IN // b) blocks of size (b_out x b) where b_out = ceil(16384 / (N_IN // b) / 128) * 128
        k_in = N_IN // b
        b_out = math.ceil((n_pad / k_in) / GROUP) * GROUP
        n_pad_actual = k_in * b_out
        k_actual = n_pad_actual // b
        p_gu = k_in * b_out * b + (stages - 1) * k_actual * b * b
        b_gu = k_in * int4_storage_bytes(b_out, b) + (stages - 1) * k_actual * int4_storage_bytes(b, b)
        p_d = (stages - 1) * k_actual * b * b + k_in * b * b_out
        b_d = (stages - 1) * k_actual * int4_storage_bytes(b, b) + k_in * int4_storage_bytes(b, b_out)
        total_params = 2 * p_gu + p_d
        total_bytes = 2 * b_gu + b_d
        reduction = 1.0 - total_bytes / dense_bytes
        mac_ratio = total_params / DENSE_MLP_PARAMS
        rows.append({
            "family": "M55C_butterfly",
            "name": f"block_butterfly_b{b}_s{stages}",
            "block_width": b,
            "stages": stages,
            "n_pad": n_pad_actual,
            "params": total_params,
            "storage_bytes": total_bytes,
            "storage_mib": total_bytes / 2**20,
            "payload_reduction": reduction,
            "macs_per_token": total_params,
            "mac_ratio_vs_dense": mac_ratio,
            "intermediate_elements": n_pad_actual,
            "sequential_ops_per_mlp": 2 * stages,
            "num_matmuls": 2 * (k_in + (stages - 1) * k_actual) + ((stages - 1) * k_actual + k_in),
            "materializes_dense": False,
            "hardware_support": "Hypothetical (dense block MatMuls + butterfly stride transpose; untested on AX8850)",
            "gate1_payload_55pct": reduction >= 0.55,
            "gate2_compute_credible": mac_ratio <= 1.25,
            "screen_eligible": reduction >= 0.55 and mac_ratio <= 1.25,
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("experiments/m55/m55_0_feasibility.json"))
    args = parser.parse_args()
    out = {
        "dimensions": {"n_in": N_IN, "n_mid": N_MID, "group": GROUP, "align": ALIGN},
        "dense_baseline": dense_baseline(),
        "candidates": kronecker_candidates() + block_diagonal_candidates() + butterfly_candidates(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2))
    print(f"Dense INT4 G128: {out['dense_baseline']['storage_mib']:.2f} MiB, {out['dense_baseline']['macs_per_token']/1e6:.2f} MMACs")
    for c in out["candidates"]:
        print(f"{c['name']:26s} | {c['storage_mib']:6.2f} MiB ({c['payload_reduction']*100:5.1f}% red) | {c['macs_per_token']/1e6:6.2f} MMACs ({c['mac_ratio_vs_dense']:.2f}x) | eligible={c['screen_eligible']}")


if __name__ == "__main__":
    main()
