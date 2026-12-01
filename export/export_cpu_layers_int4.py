import json
from pathlib import Path
import numpy as np
from safetensors import safe_open

ROOT = Path("checkpoints/Qwen2.5-Coder-14B-Instruct")
OUT = Path("models/cpu_layers_int4")

OUT.mkdir(parents=True, exist_ok=True)

index = json.loads(
    (ROOT / "model.safetensors.index.json").read_text()
)["weight_map"]

dtype = np.dtype([
    ("scale", "<f4"),
    ("q", "u1", (16,))
])

assert dtype.itemsize == 20

PROJECTIONS = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj"
]

VECTORS = [
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_proj.bias",
    "self_attn.k_proj.bias",
    "self_attn.v_proj.bias"
]

def export_matrix(key, path):
    error_sum = 0.0
    weight_sum = 0.0

    with safe_open(
        str(ROOT / index[key]),
        framework="pt",
        device="cpu"
    ) as f, open(path, "wb") as out:

        source = f.get_slice(key)
        rows, cols = source.get_shape()

        assert cols % 32 == 0

        for start in range(0, rows, 1024):
            end = min(start + 1024, rows)

            w = source[start:end].float().numpy()
            w = w.reshape(-1, 32)

            scale = np.maximum(
                w.max(axis=1) / 7.0,
                -w.min(axis=1) / 8.0
            ).astype(np.float32)

            scale = np.maximum(scale, 1e-12)

            q = np.clip(
                np.rint(w / scale[:, None]),
                -8, 7
            ).astype(np.int8)

            reconstructed = (
                q.astype(np.float32) * scale[:, None]
            )

            error_sum += np.sum(
                (w - reconstructed)**2,
                dtype=np.float64
            )

            weight_sum += np.sum(
                w**2, dtype=np.float64
            )

            unsigned = (
                q.astype(np.int16) + 8
            ).astype(np.uint8)

            packed = (
                unsigned[:, :16]
                | (unsigned[:, 16:] << 4)
            )

            blocks = np.empty(len(scale), dtype=dtype)

            blocks["scale"] = scale
            blocks["q"] = packed

            blocks.tofile(out)

    expected = rows * (cols // 32) * 20

    assert path.stat().st_size == expected

    return {
        "shape": [rows, cols],
        "bytes": expected,
        "relative_weight_rmse": float(
            np.sqrt(error_sum / weight_sum)
        )
    }

for layer in range(42, 48):
    directory = OUT / f"layer_{layer:02d}"
    directory.mkdir(exist_ok=True)

    prefix = f"model.layers.{layer}."

    metadata = {
        "layer": layer,
        "block_size": 32,
        "block_bytes": 20,
        "packing": "low_first16_high_second16",
        "weight_format": "signed_int4_offset8",
        "projections": {},
        "vectors": {}
    }

    print(f"\n=== LAYER {layer} ===", flush=True)

    for name in PROJECTIONS:
        filename = name.split(".")[-1] + ".bin"

        info = export_matrix(
            prefix + name + ".weight",
            directory / filename
        )

        metadata["projections"][name] = info

        print(
            name,
            info["shape"],
            f'{info["bytes"]/2**20:.2f} MiB',
            f'RMSE={info["relative_weight_rmse"]:.6f}',
            flush=True
        )

    for name in VECTORS:
        key = prefix + name

        with safe_open(
            str(ROOT / index[key]),
            framework="pt",
            device="cpu"
        ) as f:
            v = f.get_tensor(key).float().numpy()

        filename = name.replace(".", "_") + ".bin"

        v.astype("<f4").tofile(directory / filename)

        metadata["vectors"][name] = {
            "file": filename,
            "shape": list(v.shape)
        }

    (directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    print(f"Layer {layer}: PASS", flush=True)

print("\n=== ALL SIX LAYERS EXPORTED ===")
