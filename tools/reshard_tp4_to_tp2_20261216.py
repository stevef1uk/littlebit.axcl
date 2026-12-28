#!/usr/bin/env python3
"""Exact byte-level re-sharder from 4 existing TP-4 rank directories (r0..r3)
into 2 even TP-2 rank directories (rank_0, rank_1) — zero re-quantization.
"""

import argparse
import json
from pathlib import Path
import shutil

from reshard_tp4_to_tp5_20261216 import (
    BLOCK,
    BLOCK_BYTES,
    CONFIGS,
    balanced_range,
    reshard_col_sliced,
    reshard_row_sliced,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp4-dirs", nargs=4, required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--model-config", choices=CONFIGS, required=True)
    args = ap.parse_args()

    cfg = CONFIGS[args.model_config]
    W = 2
    H, I, L, QH, KVH, HD, V = (
        cfg["H"], cfg["I"], cfg["L"], cfg["QH"], cfg["KVH"], cfg["HD"], cfg["V"]
    )
    KD = KVH * HD
    G = QH // KVH
    src_dirs = [Path(p).resolve() for p in args.tp4_dirs]
    dst_root = Path(args.dest).resolve()
    if dst_root.exists():
        raise FileExistsError(f"destination already exists: {dst_root}")

    kvh_ranges = [balanced_range(KVH, W, r) for r in range(W)]
    qd_ranges = [(a * G * HD, b * G * HD) for (a, b) in kvh_ranges]
    kd_ranges = [(a * HD, b * HD) for (a, b) in kvh_ranges]
    i_ranges = [
        (a * BLOCK, b * BLOCK)
        for (a, b) in (balanced_range(I // BLOCK, W, r) for r in range(W))
    ]
    v_ranges = [balanced_range(V, W, r) for r in range(W)]

    rdirs = []
    for r in range(W):
        rd = dst_root / f"rank_{r}"
        rd.mkdir(parents=True, exist_ok=False)
        rdirs.append(rd)
        if r == 0:
            shutil.copyfile(src_dirs[0] / "embed_tokens_bf16.bin", rd / "embed_tokens_bf16.bin")
        shutil.copyfile(src_dirs[0] / "norm_fp32.bin", rd / "norm_fp32.bin")

    h_row_bytes = (H // BLOCK) * BLOCK_BYTES
    reshard_row_sliced(
        [d / "lm_head_int4.bin" for d in src_dirs],
        [rd / "lm_head_int4.bin" for rd in rdirs],
        h_row_bytes, V, v_ranges,
    )
    print("RESHARDED lm_head_int4.bin", flush=True)

    for l in range(L):
        sls = [d / f"layer_{l}" for d in src_dirs]
        dls = [rd / f"layer_{l}" for rd in rdirs]
        for dl in dls:
            dl.mkdir()
            shutil.copyfile(sls[0] / "input_layernorm_weight.bin", dl / "input_layernorm_weight.bin")
            shutil.copyfile(sls[0] / "post_attention_layernorm_weight.bin", dl / "post_attention_layernorm_weight.bin")

        reshard_row_sliced([sl / "q_proj.bin" for sl in sls], [dl / "q_proj.bin" for dl in dls], h_row_bytes, H, qd_ranges)
        reshard_row_sliced([sl / "k_proj.bin" for sl in sls], [dl / "k_proj.bin" for dl in dls], h_row_bytes, KD, kd_ranges)
        reshard_row_sliced([sl / "v_proj.bin" for sl in sls], [dl / "v_proj.bin" for dl in dls], h_row_bytes, KD, kd_ranges)
        reshard_col_sliced([sl / "o_proj.bin" for sl in sls], [dl / "o_proj.bin" for dl in dls], H, H, qd_ranges)
        reshard_row_sliced([sl / "self_attn_q_proj_bias.bin" for sl in sls], [dl / "self_attn_q_proj_bias.bin" for dl in dls], 4, H, qd_ranges)
        reshard_row_sliced([sl / "self_attn_k_proj_bias.bin" for sl in sls], [dl / "self_attn_k_proj_bias.bin" for dl in dls], 4, KD, kd_ranges)
        reshard_row_sliced([sl / "self_attn_v_proj_bias.bin" for sl in sls], [dl / "self_attn_v_proj_bias.bin" for dl in dls], 4, KD, kd_ranges)
        reshard_row_sliced([sl / "gate_proj.bin" for sl in sls], [dl / "gate_proj.bin" for dl in dls], h_row_bytes, I, i_ranges)
        reshard_row_sliced([sl / "up_proj.bin" for sl in sls], [dl / "up_proj.bin" for dl in dls], h_row_bytes, I, i_ranges)
        reshard_col_sliced([sl / "down_proj.bin" for sl in sls], [dl / "down_proj.bin" for dl in dls], H, I, i_ranges)
        if (l + 1) % 12 == 0 or l == L - 1:
            print(f"RESHARDED layer {l + 1}/{L}", flush=True)

    for r, rd in enumerate(rdirs):
        manifest = {"model_config": args.model_config, "world": W, "rank": r, "cfg": cfg}
        (rd / "tp_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print("TP4_TO_TP2_RESHARD_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
