#!/usr/bin/env python3
"""Shard an exported LittleBit CPU INT4 model directory into W Tensor-Parallel
rank directories (pure byte slicing, zero re-quantization), supporting both
even power-of-2 splits (W=2, 4) and uneven 5-way splits (W=5).

Split rules (exact match with distributed/tp/tp_engine_tp5_20261216.cpp):
  - KV heads (KVH): balanced integer split across W ranks; each KV head carries
    G = QH // KVH query heads. For 7B (KVH=4, W=5), ranks 0..3 hold 1 KV head
    (7 Q heads) and rank 4 holds 0 attention heads.
  - MLP intermediate (I): balanced split of (I // 32) INT4 blocks across W ranks.
    For 7B (592 blocks, W=5): [119, 119, 118, 118, 118] blocks
    = [3808, 3808, 3776, 3776, 3776] channels.
  - Vocab (V): balanced integer split across W ranks.
    For 7B/14B/32B (152064, W=5): [30413, 30413, 30413, 30413, 30412].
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


def slice_int4_rows(src: Path, dst: Path, out_f: int, in_f: int, r0: int, r1: int):
    row_bytes = (in_f // BLOCK) * BLOCK_BYTES
    expected = out_f * row_bytes
    if src.stat().st_size != expected:
        raise ValueError(f"{src}: size {src.stat().st_size} != {expected}")
    start = r0 * row_bytes
    length = (r1 - r0) * row_bytes
    with src.open("rb") as fin, dst.open("wb") as fout:
        if length == 0:
            return
        fin.seek(start)
        rem = length
        while rem > 0:
            chunk = fin.read(min(rem, 8 * 1024 * 1024))
            if not chunk:
                raise EOFError(f"unexpected EOF in {src}")
            fout.write(chunk)
            rem -= len(chunk)


def slice_int4_cols(src: Path, dst: Path, out_f: int, in_f: int, c0: int, c1: int):
    full_row_bytes = (in_f // BLOCK) * BLOCK_BYTES
    col_off = (c0 // BLOCK) * BLOCK_BYTES
    col_bytes = ((c1 - c0) // BLOCK) * BLOCK_BYTES
    expected = out_f * full_row_bytes
    if src.stat().st_size != expected:
        raise ValueError(f"{src}: size {src.stat().st_size} != {expected}")
    with src.open("rb") as fin, dst.open("wb") as fout:
        if col_bytes == 0:
            return
        data = fin.read()
        out = bytearray(out_f * col_bytes)
        for o in range(out_f):
            s = o * full_row_bytes + col_off
            out[o * col_bytes : (o + 1) * col_bytes] = data[s : s + col_bytes]
        fout.write(out)


def slice_f32(src: Path, dst: Path, total: int, i0: int, i1: int):
    if src.stat().st_size != total * 4:
        raise ValueError(f"{src}: size {src.stat().st_size} != {total * 4}")
    with src.open("rb") as fin, dst.open("wb") as fout:
        if i1 <= i0:
            return
        fin.seek(i0 * 4)
        fout.write(fin.read((i1 - i0) * 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--model-config", choices=CONFIGS, required=True)
    ap.add_argument("--world", type=int, default=5, choices=[2, 4, 5])
    args = ap.parse_args()

    cfg = CONFIGS[args.model_config]
    W = args.world
    H, I, L, QH, KVH, HD, V = (
        cfg["H"], cfg["I"], cfg["L"], cfg["QH"], cfg["KVH"], cfg["HD"], cfg["V"]
    )
    KD = KVH * HD
    G = QH // KVH
    assert QH == KVH * G
    assert H % BLOCK == 0 and I % BLOCK == 0 and HD % BLOCK == 0

    src_dir = Path(args.source).resolve()
    dst_root = Path(args.dest).resolve()
    if dst_root.exists():
        raise FileExistsError(f"destination already exists: {dst_root}")

    for r in range(W):
        rdir = dst_root / f"rank_{r}"
        rdir.mkdir(parents=True, exist_ok=False)

        kvh0, kvh1 = balanced_range(KVH, W, r)
        qh0, qh1 = kvh0 * G, kvh1 * G
        qd0, qd1 = qh0 * HD, qh1 * HD
        kd0, kd1 = kvh0 * HD, kvh1 * HD

        ib0, ib1 = balanced_range(I // BLOCK, W, r)
        i0, i1 = ib0 * BLOCK, ib1 * BLOCK

        v0, v1 = balanced_range(V, W, r)

        if r == 0:
            shutil.copyfile(src_dir / "embed_tokens_bf16.bin", rdir / "embed_tokens_bf16.bin")
        shutil.copyfile(src_dir / "norm_fp32.bin", rdir / "norm_fp32.bin")
        slice_int4_rows(src_dir / "lm_head_int4.bin", rdir / "lm_head_int4.bin", V, H, v0, v1)

        for l in range(L):
            sl = src_dir / f"layer_{l}"
            dl = rdir / f"layer_{l}"
            dl.mkdir()
            if kvh1 > kvh0:
                slice_int4_rows(sl / "q_proj.bin", dl / "q_proj.bin", H, H, qd0, qd1)
                slice_int4_rows(sl / "k_proj.bin", dl / "k_proj.bin", KD, H, kd0, kd1)
                slice_int4_rows(sl / "v_proj.bin", dl / "v_proj.bin", KD, H, kd0, kd1)
                slice_int4_cols(sl / "o_proj.bin", dl / "o_proj.bin", H, H, qd0, qd1)
                slice_f32(sl / "self_attn_q_proj_bias.bin", dl / "self_attn_q_proj_bias.bin", H, qd0, qd1)
                slice_f32(sl / "self_attn_k_proj_bias.bin", dl / "self_attn_k_proj_bias.bin", KD, kd0, kd1)
                slice_f32(sl / "self_attn_v_proj_bias.bin", dl / "self_attn_v_proj_bias.bin", KD, kd0, kd1)

            slice_int4_rows(sl / "gate_proj.bin", dl / "gate_proj.bin", I, H, i0, i1)
            slice_int4_rows(sl / "up_proj.bin", dl / "up_proj.bin", I, H, i0, i1)
            slice_int4_cols(sl / "down_proj.bin", dl / "down_proj.bin", H, I, i0, i1)

            shutil.copyfile(sl / "input_layernorm_weight.bin", dl / "input_layernorm_weight.bin")
            shutil.copyfile(sl / "post_attention_layernorm_weight.bin", dl / "post_attention_layernorm_weight.bin")

        manifest = {
            "model_config": args.model_config,
            "world": W,
            "rank": r,
            "cfg": cfg,
            "slice": {
                "kvh_off": kvh0, "kvh_l": kvh1 - kvh0,
                "qh_off": qh0, "qh_l": qh1 - qh0,
                "qd_off": qd0, "qd_l": qd1 - qd0,
                "kd_off": kd0, "kd_l": kd1 - kd0,
                "i_off": i0, "i_l": i1 - i0,
                "v_off": v0, "v_l": v1 - v0,
            },
        }
        (rdir / "tp_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(
            f"SHARDED rank_{r} -> {rdir} "
            f"(kvh={kvh1-kvh0}, qh={qh1-qh0}, i_l={i1-i0}, v_l={v1-v0})",
            flush=True,
        )

    print("TP5_SHARD_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
