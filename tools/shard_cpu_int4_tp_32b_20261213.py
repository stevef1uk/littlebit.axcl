#!/usr/bin/env python3
"""Shard an exported LittleBit CPU INT4 32B model directory into TP-4 rank
directories, supporting --only-rank r to avoid holding all 4 shards on disk
simultaneously. Preserves shard_cpu_int4_tp_20261213.py untouched."""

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


def slice_int4_rows(src: Path, dst: Path, out_f: int, in_f: int, r0: int, r1: int):
    row_bytes = (in_f // BLOCK) * BLOCK_BYTES
    expected = out_f * row_bytes
    if src.stat().st_size != expected:
        raise ValueError(f"{src}: size {src.stat().st_size} != {expected}")
    start = r0 * row_bytes
    length = (r1 - r0) * row_bytes
    with src.open("rb") as fin, dst.open("wb") as fout:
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
        fin.seek(i0 * 4)
        fout.write(fin.read((i1 - i0) * 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--model-config", choices=CONFIGS, required=True)
    ap.add_argument("--world", type=int, default=4, choices=[2, 4])
    ap.add_argument("--only-rank", type=int, default=-1, help="If >= 0, emit only this rank into --dest directly")
    args = ap.parse_args()

    cfg = CONFIGS[args.model_config]
    W = args.world
    H, I, L, QH, KVH, HD, V = cfg["H"], cfg["I"], cfg["L"], cfg["QH"], cfg["KVH"], cfg["HD"], cfg["V"]
    KD = KVH * HD
    assert QH % W == 0 and KVH % W == 0 and I % (W * BLOCK) == 0 and H % (W * BLOCK) == 0 and V % W == 0

    src_dir = Path(args.source).resolve()
    dst_root = Path(args.dest).resolve()
    ranks = [args.only_rank] if args.only_rank >= 0 else list(range(W))

    for r in ranks:
        rdir = dst_root if args.only_rank >= 0 else (dst_root / f"rank_{r}")
        if rdir.exists():
            raise FileExistsError(f"destination already exists: {rdir}")
        rdir.mkdir(parents=True, exist_ok=False)
        if r == 0:
            shutil.copyfile(src_dir / "embed_tokens_bf16.bin", rdir / "embed_tokens_bf16.bin")
        shutil.copyfile(src_dir / "norm_fp32.bin", rdir / "norm_fp32.bin")
        v_l = V // W
        slice_int4_rows(src_dir / "lm_head_int4.bin", rdir / "lm_head_int4.bin", V, H, r * v_l, (r + 1) * v_l)

        qd_l, kd_l, i_l = H // W, KD // W, I // W
        for l in range(L):
            sl = src_dir / f"layer_{l}"
            dl = rdir / f"layer_{l}"
            dl.mkdir()
            slice_int4_rows(sl / "q_proj.bin", dl / "q_proj.bin", H, H, r * qd_l, (r + 1) * qd_l)
            slice_int4_rows(sl / "k_proj.bin", dl / "k_proj.bin", KD, H, r * kd_l, (r + 1) * kd_l)
            slice_int4_rows(sl / "v_proj.bin", dl / "v_proj.bin", KD, H, r * kd_l, (r + 1) * kd_l)
            slice_int4_cols(sl / "o_proj.bin", dl / "o_proj.bin", H, H, r * qd_l, (r + 1) * qd_l)
            slice_int4_rows(sl / "gate_proj.bin", dl / "gate_proj.bin", I, H, r * i_l, (r + 1) * i_l)
            slice_int4_rows(sl / "up_proj.bin", dl / "up_proj.bin", I, H, r * i_l, (r + 1) * i_l)
            slice_int4_cols(sl / "down_proj.bin", dl / "down_proj.bin", H, I, r * i_l, (r + 1) * i_l)

            shutil.copyfile(sl / "input_layernorm_weight.bin", dl / "input_layernorm_weight.bin")
            shutil.copyfile(sl / "post_attention_layernorm_weight.bin", dl / "post_attention_layernorm_weight.bin")
            slice_f32(sl / "self_attn_q_proj_bias.bin", dl / "self_attn_q_proj_bias.bin", H, r * qd_l, (r + 1) * qd_l)
            slice_f32(sl / "self_attn_k_proj_bias.bin", dl / "self_attn_k_proj_bias.bin", KD, r * kd_l, (r + 1) * kd_l)
            slice_f32(sl / "self_attn_v_proj_bias.bin", dl / "self_attn_v_proj_bias.bin", KD, r * kd_l, (r + 1) * kd_l)

        manifest = {"model_config": args.model_config, "world": W, "rank": r, "cfg": cfg}
        (rdir / "tp_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"SHARDED rank_{r} -> {rdir}", flush=True)

    print("TP_SHARD_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
