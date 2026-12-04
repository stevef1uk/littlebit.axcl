"""Export original MLP projections as signed symmetric INT4-G32 artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pack(weight: torch.Tensor) -> tuple[np.ndarray, np.ndarray, float]:
    weight = weight.float().contiguous()
    out_features, in_features = weight.shape
    assert in_features % 32 == 0
    groups = weight.reshape(out_features, in_features // 32, 32)
    scales = groups.abs().amax(dim=-1, keepdim=True).div(7).clamp_min(2**-24)
    scales_fp16 = scales.squeeze(-1).half()
    codes = torch.round(groups / scales.float()).clamp(-7, 7).to(torch.int8)
    nibbles = codes.to(torch.int16) & 15
    packed = (
        nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)
    ).to(torch.uint8)
    low = (packed & 15).to(torch.int16)
    high = (packed >> 4).to(torch.int16)
    decoded_codes = torch.stack((low, high), dim=-1).reshape_as(codes)
    decoded_codes = torch.where(
        decoded_codes >= 8, decoded_codes - 16, decoded_codes
    ).to(torch.int8)
    assert torch.equal(decoded_codes, codes)
    decoded = (
        decoded_codes.float() * scales.float()
    ).reshape_as(weight)
    expected = (codes.float() * scales.float()).reshape_as(weight)
    assert torch.equal(decoded, expected)
    return packed.reshape(out_features, in_features // 2).numpy(), scales_fp16.numpy(), float(
        (decoded - weight).norm() / weight.norm()
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", nargs="+", type=int, default=list(range(38, 45)))
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "research/m22c_energy_aware/results/m23_dense_int4",
    )
    args = parser.parse_args()
    weight_map = json.loads(
        (MODEL / "model.safetensors.index.json").read_text()
    )["weight_map"]
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "m23_dense_int4_g32_v1",
        "group_size": 32,
        "code_range": [-7, 7],
        "scale_dtype": "float16",
        "layers": {},
    }

    for layer in args.layers:
        layer_dir = args.output / f"layer_{layer:02d}"
        layer_dir.mkdir(exist_ok=False)
        arrays = {}
        errors = {}
        for projection in ("gate", "up", "down"):
            name = f"model.layers.{layer}.mlp.{projection}_proj.weight"
            shard = MODEL / weight_map[name]
            with safe_open(str(shard), framework="pt", device="cpu") as handle:
                weight = handle.get_tensor(name)
            packed, scales, error = pack(weight)
            arrays[f"{projection}_packed"] = packed
            arrays[f"{projection}_scales"] = scales
            errors[projection] = error
        path = layer_dir / "weights.npz"
        np.savez(path, **arrays)
        with np.load(path, allow_pickle=False) as saved:
            for name, array in arrays.items():
                assert np.array_equal(saved[name], array)
        layer_manifest = {
            "layer": layer,
            "format": "dense_int4_g32",
            "group_size": 32,
            "code_range": [-7, 7],
            "weights_sha256": sha256(path),
            "relative_weight_errors": errors,
            "arrays": {
                name: {
                    "shape": list(array.shape),
                    "dtype": str(array.dtype),
                    "bytes": int(array.nbytes),
                }
                for name, array in arrays.items()
            },
            "packed_bytes": int(sum(array.nbytes for array in arrays.values())),
            "npz_bytes": path.stat().st_size,
        }
        (layer_dir / "manifest.json").write_text(json.dumps(layer_manifest, indent=2))
        manifest["layers"][str(layer)] = layer_manifest
        print(layer, layer_manifest["packed_bytes"], errors, flush=True)

    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
