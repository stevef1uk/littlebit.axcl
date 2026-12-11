#!/usr/bin/env python3
"""Extract a single tensor from a safetensors file as raw bytes.

Used to pull the 0.5B token embedding out as BF16 without any extra
dependencies (pure stdlib + struct). The tensor payload is already
row-major little-endian in the safetensors container, so it is copied
verbatim.

Example:
  python3 export/export_embedding_bf16.py \
    --safetensors checkpoints/Qwen2.5-Coder-0.5B-Instruct/model.safetensors \
    --tensor model.embed_tokens.weight \
    --out models/cpu_draft_05b_int4/embed_tokens_bf16.bin
"""

import argparse
import json
import os
import struct
import sys


def read_header(path):
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("file too short for safetensors header")
        (n,) = struct.unpack("<Q", raw)
        header = json.loads(f.read(n))
        return header, 8 + n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--safetensors", required=True)
    p.add_argument("--tensor", default="model.embed_tokens.weight")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    header, data_start = read_header(args.safetensors)
    if args.tensor not in header:
        raise SystemExit(f"tensor {args.tensor!r} not in file")

    info = header[args.tensor]
    dtype = info["dtype"]
    shape = info["shape"]
    begin, end = info["data_offsets"]
    nbytes = end - begin

    if dtype not in ("BF16", "F16", "F32"):
        raise SystemExit(f"unsupported dtype {dtype}")
    if len(shape) != 2:
        raise SystemExit(f"expected 2-D tensor, got shape {shape}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.safetensors, "rb") as f:
        f.seek(data_start + begin)
        payload = f.read(nbytes)

    with open(args.out, "wb") as out:
        out.write(payload)

    print(f"{args.tensor}: dtype={dtype} shape={shape} bytes={nbytes} -> {args.out}")


if __name__ == "__main__":
    sys.exit(main())
