#!/usr/bin/env python3
"""Split one exported 32B layer into four experimental tensor-parallel shards."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


H, I, K, RANKS = 5120, 27648, 1024, 4
BLOCK_BYTES = 20
ROW_SPLIT = {
    "q_proj.bin": (H, H),
    "k_proj.bin": (K, H),
    "v_proj.bin": (K, H),
    "gate_proj.bin": (I, H),
    "up_proj.bin": (I, H),
}
COLUMN_SPLIT = {"o_proj.bin": (H, H), "down_proj.bin": (H, I)}
BIAS_SPLIT = {
    "self_attn_q_proj_bias.bin": H,
    "self_attn_k_proj_bias.bin": K,
    "self_attn_v_proj_bias.bin": K,
}
NORMS = ["input_layernorm_weight.bin", "post_attention_layernorm_weight.bin"]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    for name, (rows, cols) in (ROW_SPLIT | COLUMN_SPLIT).items():
        if (args.source / name).stat().st_size != rows * (cols // 32) * BLOCK_BYTES:
            raise ValueError(f"unexpected tensor size: {name}")
    for name, count in BIAS_SPLIT.items():
        if (args.source / name).stat().st_size != count * 4:
            raise ValueError(f"unexpected bias size: {name}")
    for name in NORMS:
        if (args.source / name).stat().st_size != H * 4:
            raise ValueError(f"unexpected norm size: {name}")

    args.destination.mkdir()
    for rank in range(RANKS):
        rank_dir = args.destination / f"rank_{rank}"
        rank_dir.mkdir()
        for name, (rows, cols) in (ROW_SPLIT | COLUMN_SPLIT).items():
            src = np.memmap(args.source / name, mode="r", dtype="V20",
                            shape=(rows, cols // 32))
            if name in ROW_SPLIT:
                count = rows // RANKS
                part = src[rank * count:(rank + 1) * count, :]
            else:
                count = (cols // 32) // RANKS
                part = src[:, rank * count:(rank + 1) * count]
            output = rank_dir / name
            part.tofile(output)
            actual = np.memmap(output, mode="r", dtype="V20", shape=part.shape)
            if not np.array_equal(part, actual):
                raise RuntimeError(f"shard content mismatch: {output}")
        for name, count in BIAS_SPLIT.items():
            src = np.memmap(args.source / name, mode="r", dtype="<f4", shape=(count,))
            part = src[rank * (count // RANKS):(rank + 1) * (count // RANKS)]
            part.tofile(rank_dir / name)
        for name in NORMS:
            (rank_dir / name).write_bytes((args.source / name).read_bytes())
        sums = {p.name: digest(p) for p in sorted(rank_dir.iterdir())}
        (rank_dir / "sha256.json").write_text(json.dumps(sums, indent=2) + "\n")
        print(f"PASS rank={rank} files={len(sums)}", flush=True)


if __name__ == "__main__":
    main()
