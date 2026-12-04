"""M55A: Kronecker-structured operators for Qwen2.5-Coder-14B MLP."""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from m55_common import (
    GROUP, check_resources, dense_baselines, dense_mlp, dequantize_int4,
    load_splits, load_weights, metrics, q4_dequant, quantize_int4_row, telemetry,
)
from m55_0_feasibility import int4_storage_bytes, kronecker_candidates


def kronecker_svd(w, m1, n1, m2, n2, max_terms):
    """Exact rearranged-matrix SVD: W ~ sum_i kron(A_i, B_i)."""
    assert w.shape == (m1 * m2, n1 * n2)
    rw = w.reshape(m1, m2, n1, n2).permute(0, 2, 1, 3).reshape(m1 * n1, m2 * n2)
    u, s, vh = torch.linalg.svd(rw, full_matrices=False)
    k = min(max_terms, len(s))
    rt_s = s[:k].sqrt()
    A = (u[:, :k] * rt_s).T.reshape(k, m1, n1).contiguous()
    B = (vh[:k, :] * rt_s[:, None]).reshape(k, m2, n2).contiguous()
    return A, B


def kron_forward(x, A, B, order="xb"):
    """Matrix-free y = sum_t (A_t kron B_t) x without materializing W."""
    t, m1, n1 = A.shape
    _, m2, n2 = B.shape
    xb = x.reshape(x.shape[0], n1, n2)
    if order == "xb":
        z = torch.einsum("bjk,tmk->btjm", xb, B)
        y = torch.einsum("tij,btjm->bim", A, z)
    else:
        z = torch.einsum("tij,bjk->btik", A, xb)
        y = torch.einsum("btik,tmk->bim", z, B)
    return y.reshape(x.shape[0], m1 * m2)


def quantize_factors(A, B):
    """Quantize Kronecker factors to simulated INT4 with FP16 scales."""
    t, m1, n1 = A.shape
    _, m2, n2 = B.shape
    a_flat = A.reshape(t * m1, n1)
    Aq = (q4_dequant(a_flat) if n1 % GROUP == 0 else dequantize_int4(*quantize_int4_row(a_flat))).reshape(t, m1, n1)
    b_flat = B.reshape(t * m2, n2)
    Bq = (q4_dequant(b_flat) if n2 % GROUP == 0 else dequantize_int4(*quantize_int4_row(b_flat))).reshape(t, m2, n2)
    return Aq, Bq


def kron_mlp(x, factors, orders):
    def run_chunk(t):
        g = kron_forward(t, *factors[0], order=orders[0])
        u = kron_forward(t, *factors[1], order=orders[1])
        return kron_forward(F.silu(g) * u, *factors[2], order=orders[2])
    return torch.cat([run_chunk(c) for c in x.split(128)])


def kron_macs(m1, n1, m2, n2, terms, order):
    if order == "xb":
        return terms * (n1 * n2 * m2 + m1 * n1 * m2)
    return terms * (m1 * n1 * n2 + m1 * n2 * m2)


def self_test():
    torch.manual_seed(55)
    m1, n1, m2, n2 = 6, 4, 8, 8
    w = torch.randn(m1 * m2, n1 * n2)
    A, B = kronecker_svd(w, m1, n1, m2, n2, 24)
    explicit = sum(torch.kron(A[i], B[i]) for i in range(A.shape[0]))
    x = torch.randn(5, n1 * n2)
    y_exp = x @ explicit.T
    y_xb = kron_forward(x, A, B, "xb")
    y_ax = kron_forward(x, A, B, "ax")
    assert torch.allclose(y_exp, y_xb, atol=1e-4, rtol=1e-4)
    assert torch.allclose(y_exp, y_ax, atol=1e-4, rtol=1e-4)
    assert torch.allclose(w, explicit, atol=1e-4, rtol=1e-4)
    assert kron_macs(108, 40, 128, 128, 8, "xb") == 8 * (40 * 128 * 128 + 108 * 40 * 128)
    Aq, Bq = quantize_factors(A, B)
    assert Aq.shape == A.shape and Bq.shape == B.shape and torch.isfinite(Aq).all()
    print("M55A SELF TEST PASS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=27)
    parser.add_argument("--output", type=Path, default=Path("experiments/m55/m55a_layer27.json"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    res_init = check_resources()
    start = time.monotonic()
    device = "cuda"
    fit, val, ev, split_meta = load_splits(args.layer, device)
    ws = load_weights(args.layer, device)
    teacher_eval = dense_mlp(ev, ws)
    baselines = dense_baselines(ws, ev, teacher_eval)
    base_int4 = baselines["dense_int4_g128"]
    gate_rel = base_int4["relative_l2"] * 1.25
    gate_tok = base_int4["mean_token_relative_l2"] * 1.25

    feasible = {c["name"]: c for c in kronecker_candidates() if c["screen_eligible"]}
    families = [
        ("kron_128x128", 108, 40, 128, 128, (1, 2, 4, 8, 16, 32, 64), ("xb", "xb", "ax")),
        ("kron_64x64", 216, 80, 64, 64, (1, 2, 4, 8, 16, 32), ("xb", "xb", "ax")),
        ("kron_256x256", 54, 20, 256, 256, (1, 2, 4, 8, 16, 32), ("xb", "xb", "ax")),
    ]
    results = []
    for label, m1, n1, m2, n2, term_list, orders in families:
        max_t = max(term_list)
        gu_factors = [
            kronecker_svd(ws[0], m1, n1, m2, n2, max_t),
            kronecker_svd(ws[1], m1, n1, m2, n2, max_t),
            kronecker_svd(ws[2], n1, m1, n2, m2, max_t),
        ]
        for t in term_list:
            name = f"{label}_t{t}"
            assert name in feasible
            fs_fp32 = [(A[:t], B[:t]) for A, B in gu_factors]
            fs_int4 = [quantize_factors(A, B) for A, B in fs_fp32]
            m_fp32 = metrics(kron_mlp(ev, fs_fp32, orders), teacher_eval)
            m_int4 = metrics(kron_mlp(ev, fs_int4, orders), teacher_eval)
            macs = 2 * kron_macs(m1, n1, m2, n2, t, orders[0]) + kron_macs(n1, m1, n2, m2, t, orders[2])
            assert macs == feasible[name]["macs_per_token"]
            passes = m_int4["relative_l2"] <= gate_rel and m_int4["mean_token_relative_l2"] <= gate_tok
            row = {
                "name": name,
                "terms": t,
                "factor_A": [m1, n1],
                "factor_B": [m2, n2],
                "storage_bytes": feasible[name]["storage_bytes"],
                "payload_reduction": feasible[name]["payload_reduction"],
                "macs_per_token": macs,
                "fp32": m_fp32,
                "int4": m_int4,
                "passes_gate3": passes,
            }
            results.append(row)
            print(f"{name:18s} | red={row['payload_reduction']*100:5.1f}% | fp32={m_fp32['relative_l2']:.4f} | int4={m_int4['relative_l2']:.4f} | tok={m_int4['mean_token_relative_l2']:.4f} | pass={passes}", flush=True)
            del fs_fp32, fs_int4
        del gu_factors
        torch.cuda.empty_cache()

    out = {
        "experiment": "M55A",
        "layer": args.layer,
        "dataset": split_meta,
        "baselines": baselines,
        "gate3_thresholds": {"relative_l2": gate_rel, "mean_token_relative_l2": gate_tok},
        "configs": results,
        "best_int4": min(results, key=lambda r: r["int4"]["relative_l2"]),
        "runtime_seconds": time.monotonic() - start,
        "resources_init": res_init,
        "telemetry": telemetry(device),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False))
    print(f"Saved {args.output} in {out['runtime_seconds']:.1f}s")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
