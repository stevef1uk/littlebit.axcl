#!/usr/bin/env python3
"""Exact byte-level re-sharder from 4 existing TP-4 rank directories (r0..r3)
into 5 uneven TP-5 rank directories (rank_0..rank_4) — zero re-quantization,
runs 100% inside the Pi cluster without copying full checkpoints over Wi-Fi.

Supports 7b, 14b, and 32b LittleBit CPU INT4 models.
"""

import argparse
import json
from pathlib import Path
import shutil

BLOCK = 32
BLOCK_BYTES = 20

CONFIGS = {
    "7b":  {"H": 3584, "I": 18944, "L": 28, "QH": 28, "KVH": 4, "HD": 128, "V": 152064},
    "14b": {"H": 5120, "I": 13824, "L": 48, "QH": 40, "KVH": 8, "HD": 128, "V": 152064},
    "32b": {"H": 5120, "I": 27648, "L": 64, "QH": 40, "KVH": 8, "HD": 128, "V": 152064},
}


def balanced_range(total: int, world: int, rank: int):
    base = total // world
    rem = total % world
    start = rank * base + min(rank, rem)
    count = base + (1 if rank < rem else 0)
    return start, start + count


def reshard_row_sliced(src_paths, dst_paths, row_bytes: int, total_rows: int, ranges):
    """Concatenate 4 row-sliced files virtually and write 5 row-sliced outputs."""
    src_sizes = [p.stat().st_size for p in src_paths]
    if sum(src_sizes) != total_rows * row_bytes:
        raise ValueError(f"{src_paths[0].name}: sum(sizes)={sum(src_sizes)} != {total_rows * row_bytes}")

    # Stream sequentially through the 4 source files into the 5 destination files.
    fins = [p.open("rb") for p in src_paths]
    try:
        src_idx = 0
        src_rem = src_sizes[0]

        def read_exact(nbytes: int, fout):
            nonlocal src_idx, src_rem
            rem = nbytes
            while rem > 0:
                while src_rem == 0:
                    src_idx += 1
                    src_rem = src_sizes[src_idx]
                take = min(rem, src_rem, 8 * 1024 * 1024)
                chunk = fins[src_idx].read(take)
                if len(chunk) != take:
                    raise EOFError(f"short read on {src_paths[src_idx]}")
                fout.write(chunk)
                src_rem -= take
                rem -= take

        for dst_p, (r0, r1) in zip(dst_paths, ranges):
            if dst_p is None or r1 <= r0:
                continue
            with dst_p.open("wb") as fout:
                read_exact((r1 - r0) * row_bytes, fout)
    finally:
        for f in fins:
            f.close()


def reshard_col_sliced(src_paths, dst_paths, out_f: int, in_f: int, col_ranges):
    """Re-assemble column-sliced INT4 weight [out_f, in_f] from 4 TP-4 files and
    write 5 TP-5 column-sliced outputs row-by-row (low peak RAM)."""
    full_row_bytes = (in_f // BLOCK) * BLOCK_BYTES
    src_row_bytes = [p.stat().st_size // out_f for p in src_paths]
    if sum(src_row_bytes) != full_row_bytes:
        raise ValueError(f"{src_paths[0].name}: col sum {sum(src_row_bytes)} != {full_row_bytes}")

    dst_slices = [
        ((c0 // BLOCK) * BLOCK_BYTES, (c1 // BLOCK) * BLOCK_BYTES)
        for (c0, c1) in col_ranges
    ]
    fins = [p.open("rb") for p in src_paths]
    fouts = [
        (p.open("wb") if (p is not None and c1 > c0) else None)
        for p, (c0, c1) in zip(dst_paths, col_ranges)
    ]
    try:
        chunk_rows = 256
        for r_base in range(0, out_f, chunk_rows):
            n_rows = min(chunk_rows, out_f - r_base)
            parts = [f.read(n_rows * rb) for f, rb in zip(fins, src_row_bytes)]
            out_bufs = [bytearray() if fo is not None else None for fo in fouts]
            for i in range(n_rows):
                full_row = b"".join(
                    parts[k][i * src_row_bytes[k] : (i + 1) * src_row_bytes[k]]
                    for k in range(4)
                )
                for j, (s0, s1) in enumerate(dst_slices):
                    if out_bufs[j] is not None:
                        out_bufs[j].extend(full_row[s0:s1])
            for fo, buf in zip(fouts, out_bufs):
                if fo is not None:
                    fo.write(buf)
    finally:
        for f in fins:
            f.close()
        for fo in fouts:
            if fo is not None:
                fo.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp4-dirs", nargs=4, required=True, help="4 existing TP-4 rank directories (r0 r1 r2 r3)")
    ap.add_argument("--dest", required=True, help="Destination root for rank_0..rank_4")
    ap.add_argument("--model-config", choices=CONFIGS, required=True)
    args = ap.parse_args()

    cfg = CONFIGS[args.model_config]
    W = 5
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

    reshard_row_sliced(
        [d / "lm_head_int4.bin" for d in src_dirs],
        [rd / "lm_head_int4.bin" for rd in rdirs],
        (H // BLOCK) * BLOCK_BYTES,
        V,
        v_ranges,
    )
    print("RESHARDED lm_head_int4.bin", flush=True)

    h_row_bytes = (H // BLOCK) * BLOCK_BYTES
    for l in range(L):
        sls = [d / f"layer_{l}" for d in src_dirs]
        dls = [rd / f"layer_{l}" for rd in rdirs]
        for dl in dls:
            dl.mkdir()
            shutil.copyfile(sls[0] / "input_layernorm_weight.bin", dl / "input_layernorm_weight.bin")
            shutil.copyfile(sls[0] / "post_attention_layernorm_weight.bin", dl / "post_attention_layernorm_weight.bin")

        reshard_row_sliced(
            [sl / "q_proj.bin" for sl in sls],
            [(dl / "q_proj.bin" if qd_ranges[r][1] > qd_ranges[r][0] else None) for r, dl in enumerate(dls)],
            h_row_bytes, H, qd_ranges,
        )
        reshard_row_sliced(
            [sl / "k_proj.bin" for sl in sls],
            [(dl / "k_proj.bin" if kd_ranges[r][1] > kd_ranges[r][0] else None) for r, dl in enumerate(dls)],
            h_row_bytes, KD, kd_ranges,
        )
        reshard_row_sliced(
            [sl / "v_proj.bin" for sl in sls],
            [(dl / "v_proj.bin" if kd_ranges[r][1] > kd_ranges[r][0] else None) for r, dl in enumerate(dls)],
            h_row_bytes, KD, kd_ranges,
        )
        reshard_col_sliced(
            [sl / "o_proj.bin" for sl in sls],
            [(dl / "o_proj.bin" if qd_ranges[r][1] > qd_ranges[r][0] else None) for r, dl in enumerate(dls)],
            H, H, qd_ranges,
        )
        reshard_row_sliced(
            [sl / "self_attn_q_proj_bias.bin" for sl in sls],
            [(dl / "self_attn_q_proj_bias.bin" if qd_ranges[r][1] > qd_ranges[r][0] else None) for r, dl in enumerate(dls)],
            4, H, qd_ranges,
        )
        reshard_row_sliced(
            [sl / "self_attn_k_proj_bias.bin" for sl in sls],
            [(dl / "self_attn_k_proj_bias.bin" if kd_ranges[r][1] > kd_ranges[r][0] else None) for r, dl in enumerate(dls)],
            4, KD, kd_ranges,
        )
        reshard_row_sliced(
            [sl / "self_attn_v_proj_bias.bin" for sl in sls],
            [(dl / "self_attn_v_proj_bias.bin" if kd_ranges[r][1] > kd_ranges[r][0] else None) for r, dl in enumerate(dls)],
            4, KD, kd_ranges,
        )
        reshard_row_sliced(
            [sl / "gate_proj.bin" for sl in sls],
            [dl / "gate_proj.bin" for dl in dls],
            h_row_bytes, I, i_ranges,
        )
        reshard_row_sliced(
            [sl / "up_proj.bin" for sl in sls],
            [dl / "up_proj.bin" for dl in dls],
            h_row_bytes, I, i_ranges,
        )
        reshard_col_sliced(
            [sl / "down_proj.bin" for sl in sls],
            [dl / "down_proj.bin" for dl in dls],
            H, I, i_ranges,
        )
        if (l + 1) % 8 == 0 or l == L - 1:
            print(f"RESHARDED layer {l + 1}/{L}", flush=True)

    for r, rd in enumerate(rdirs):
        manifest = {
            "model_config": args.model_config,
            "world": W,
            "rank": r,
            "cfg": cfg,
            "slice": {
                "kvh_off": kvh_ranges[r][0], "kvh_l": kvh_ranges[r][1] - kvh_ranges[r][0],
                "qd_off": qd_ranges[r][0], "qd_l": qd_ranges[r][1] - qd_ranges[r][0],
                "kd_off": kd_ranges[r][0], "kd_l": kd_ranges[r][1] - kd_ranges[r][0],
                "i_off": i_ranges[r][0], "i_l": i_ranges[r][1] - i_ranges[r][0],
                "v_off": v_ranges[r][0], "v_l": v_ranges[r][1] - v_ranges[r][0],
            },
        }
        (rd / "tp_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print("TP4_TO_TP5_RESHARD_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
