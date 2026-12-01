import json
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open

ROOT = Path("checkpoints/Qwen2.5-Coder-14B-Instruct")
OUT = Path("models/cpu_head_int4")
OUT.mkdir(parents=True, exist_ok=True)

HIDDEN = 5120
VOCAB = 152064
BLOCK = 32
CHUNK = 1024

index = json.loads(
    (ROOT / "model.safetensors.index.json").read_text()
)["weight_map"]

# Match the C++ Block structure exactly:
# float32 scale followed by 16 packed bytes.
dtype = np.dtype([
    ("scale", "<f4"),
    ("q", "u1", (16,))
])

assert dtype.itemsize == 20

path = OUT / "lm_head_int4.bin"

error_sum = 0.0
weight_sum = 0.0

with safe_open(
    str(ROOT / index["lm_head.weight"]),
    framework="pt",
    device="cpu"
) as f, open(path, "wb") as out:

    weights = f.get_slice("lm_head.weight")

    for start in range(0, VOCAB, CHUNK):
        end = min(start + CHUNK, VOCAB)

        w = weights[start:end].float().numpy()
        w = w.reshape(-1, BLOCK)

        scale = np.maximum(
            w.max(axis=1) / 7.0,
            -w.min(axis=1) / 8.0
        ).astype(np.float32)

        scale = np.maximum(scale, 1e-12)

        q = np.clip(
            np.rint(w / scale[:, None]),
            -8, 7
        ).astype(np.int8)

        reconstructed = q.astype(np.float32) * scale[:, None]

        error_sum += np.sum(
            (w - reconstructed)**2,
            dtype=np.float64
        )

        weight_sum += np.sum(
            w**2, dtype=np.float64
        )

        unsigned = (q.astype(np.int16) + 8).astype(np.uint8)

        packed = unsigned[:, :16] | (
            unsigned[:, 16:] << 4
        )

        blocks = np.empty(len(scale), dtype=dtype)
        blocks["scale"] = scale
        blocks["q"] = packed
        blocks.tofile(out)

        if start % 16384 == 0:
            print(f"Exported {end}/{VOCAB} rows", flush=True)

with safe_open(
    str(ROOT / index["model.norm.weight"]),
    framework="pt",
    device="cpu"
) as f:
    norm = f.get_tensor("model.norm.weight")
    norm.float().numpy().astype("<f4").tofile(
        OUT / "norm_fp32.bin"
    )

expected = VOCAB * (HIDDEN // BLOCK) * 20
assert path.stat().st_size == expected

metadata = {
    "hidden_size": HIDDEN,
    "vocab_size": VOCAB,
    "block_size": BLOCK,
    "block_bytes": 20,
    "rms_norm_eps": 1e-6,
    "weight_format": "signed_int4_offset8",
    "packing": "low_first16_high_second16",
    "weight_bytes": expected,
    "relative_weight_rmse": float(
        np.sqrt(error_sum / weight_sum)
    )
}

(OUT / "metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n=== EXPORT COMPLETE ===")
print(json.dumps(metadata, indent=2))
print(f"Packed head: {expected / 2**20:.2f} MiB")
print("File size verification: PASS")
