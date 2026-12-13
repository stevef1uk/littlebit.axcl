#!/usr/bin/env python3
"""Export selected Qwen2.5-Coder BF16 safetensors to CPU INT4 shards."""

import argparse
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np


MODEL_CONFIG = {
    "model_type": "qwen2",
    "hidden_size": 3584,
    "intermediate_size": 18944,
    "num_hidden_layers": 28,
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "vocab_size": 152064,
}
MODEL_CONFIG_14B = {
    "model_type": "qwen2",
    "hidden_size": 5120,
    "intermediate_size": 13824,
    "num_hidden_layers": 48,
    "num_attention_heads": 40,
    "num_key_value_heads": 8,
    "vocab_size": 152064,
    "hidden_act": "silu",
    "rope_theta": 1000000.0,
    "rms_norm_eps": 1e-6,
    "use_sliding_window": False,
    "tie_word_embeddings": False,
}
MODEL_CONFIG_32B = {
    "model_type": "qwen2",
    "hidden_size": 5120,
    "intermediate_size": 27648,
    "num_hidden_layers": 64,
    "num_attention_heads": 40,
    "num_key_value_heads": 8,
    "vocab_size": 152064,
    "hidden_act": "silu",
    "rope_theta": 1000000.0,
    "rms_norm_eps": 1e-6,
    "use_sliding_window": False,
    "tie_word_embeddings": False,
}
MODELS = {
    "7b": ("Qwen2.5-Coder-7B-Instruct", MODEL_CONFIG),
    "14b": ("Qwen2.5-Coder-14B-Instruct", MODEL_CONFIG_14B),
    "32b": ("Qwen2.5-Coder-32B-Instruct", MODEL_CONFIG_32B),
}
BLOCK = 32
BLOCK_BYTES = 20
ROWS_PER_CHUNK = 128
COPY_BYTES = 8 * 1024 * 1024


class SafetensorsSource:
    def __init__(self, source, model_config=MODEL_CONFIG):
        self.source = Path(source).resolve()
        self.model_config = model_config
        with (self.source / "config.json").open() as stream:
            config = json.load(stream)
        for key, expected in model_config.items():
            if config.get(key) != expected:
                raise ValueError(
                    f"config.json {key}={config.get(key)!r}; expected {expected!r}"
                )
        if config.get("tie_word_embeddings", False):
            raise ValueError("expected an untied LM head")

        with (self.source / "model.safetensors.index.json").open() as stream:
            self.weight_map = json.load(stream)["weight_map"]
        self.headers = {}

    def header(self, shard_name):
        if shard_name not in self.headers:
            path = (self.source / shard_name).resolve()
            if self.source not in path.parents:
                raise ValueError(f"{name}: shard path escapes the checkpoint directory")
            with path.open("rb") as stream:
                raw_len = stream.read(8)
                if len(raw_len) != 8:
                    raise ValueError(f"short safetensors header: {path}")
                header_len = struct.unpack("<Q", raw_len)[0]
                if header_len <= 0 or header_len > 64 * 1024 * 1024:
                    raise ValueError(f"invalid safetensors header size: {path}")
                raw_header = stream.read(header_len)
                if len(raw_header) != header_len:
                    raise ValueError(f"truncated safetensors header: {path}")
            self.headers[shard_name] = (8 + header_len, json.loads(raw_header))
        return self.headers[shard_name]

    def locate(self, name, shape):
        try:
            shard_name = self.weight_map[name]
        except KeyError as exc:
            raise ValueError(f"missing tensor in weight index: {name}") from exc
        data_base, header = self.header(shard_name)
        try:
            meta = header[name]
        except KeyError as exc:
            raise ValueError(f"missing tensor in shard header: {name}") from exc
        if meta.get("dtype") != "BF16" or meta.get("shape") != list(shape):
            raise ValueError(
                f"{name}: expected BF16 {list(shape)}, got "
                f"{meta.get('dtype')} {meta.get('shape')}"
            )
        offsets = meta.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(value, int) for value in offsets)
        ):
            raise ValueError(f"{name}: invalid tensor byte range")
        start, end = offsets
        elements = math.prod(shape)
        if start < 0 or end < start or end - start != elements * 2:
            raise ValueError(f"{name}: invalid tensor byte range")
        path = self.source / shard_name
        if data_base + end > path.stat().st_size:
            raise ValueError(f"{name}: tensor range extends past shard")
        return path, data_base + start, elements

    def read_bf16(self, name, shape):
        path, offset, elements = self.locate(name, shape)
        return np.memmap(
            path, dtype="<u2", mode="r", offset=offset, shape=(elements,)
        )


def quantize_tensor(source, tensor_name, shape, destination):
    rows, cols = shape
    if rows <= 0 or cols <= 0 or cols % BLOCK:
        raise ValueError(f"{tensor_name}: invalid INT4 matrix shape {shape}")
    blocks_per_row = cols // BLOCK
    raw = source.read_bf16(tensor_name, shape).reshape(rows, cols)
    sum_sq_error = 0.0
    sum_sq_reference = 0.0

    with Path(destination).open("xb") as output:
        for row_start in range(0, rows, ROWS_PER_CHUNK):
            row_end = min(rows, row_start + ROWS_PER_CHUNK)
            bf16 = np.array(raw[row_start:row_end], dtype=np.uint32, copy=True)
            bf16 <<= 16
            weights = bf16.view(np.float32).reshape(
                row_end - row_start, blocks_per_row, BLOCK
            )
            if not np.isfinite(weights).all():
                raise ValueError(f"{tensor_name}: non-finite BF16 values")

            block_min = np.minimum(weights.min(axis=2), np.float32(0.0))
            block_max = np.maximum(weights.max(axis=2), np.float32(0.0))
            scales = np.maximum(
                np.maximum(-block_min / 8.0, block_max / 7.0),
                np.float32(1e-12),
            )
            quantized = np.rint(weights / scales[:, :, None])
            quantized = np.clip(quantized, -8, 7).astype(np.int8)

            unpacked = quantized.astype(np.int16) + 8
            packed = (
                unpacked[:, :, :16] | (unpacked[:, :, 16:] << 4)
            ).astype(np.uint8)

            blocks = np.empty(
                (row_end - row_start, blocks_per_row, BLOCK_BYTES),
                dtype=np.uint8,
            )
            blocks[:, :, :4].view("<f4").reshape(
                row_end - row_start, blocks_per_row
            )[:] = scales.astype("<f4")
            blocks[:, :, 4:] = packed
            blocks.tofile(output)

            reconstructed = quantized.astype(np.float32) * scales[:, :, None]
            difference = reconstructed - weights
            sum_sq_error += float(np.sum(difference * difference, dtype=np.float64))
            sum_sq_reference += float(np.sum(weights * weights, dtype=np.float64))

    relative_rmse = math.sqrt(
        sum_sq_error / max(sum_sq_reference, 1e-30)
    )
    expected_size = rows * blocks_per_row * BLOCK_BYTES
    if Path(destination).stat().st_size != expected_size:
        raise IOError(f"{destination}: output size mismatch")
    return {
        "tensor": tensor_name,
        "shape": list(shape),
        "bytes": expected_size,
        "relative_rmse": relative_rmse,
    }


def copy_bf16_tensor(source, tensor_name, shape, destination):
    path, offset, elements = source.locate(tensor_name, shape)
    remaining = elements * 2
    with path.open("rb") as input_stream, Path(destination).open("xb") as output:
        input_stream.seek(offset)
        while remaining:
            chunk = input_stream.read(min(COPY_BYTES, remaining))
            if not chunk:
                raise IOError(f"{tensor_name}: truncated tensor data")
            output.write(chunk)
            remaining -= len(chunk)
    return {"tensor": tensor_name, "shape": list(shape), "bytes": elements * 2}


def write_f32_vector(source, tensor_name, length, destination):
    raw = source.read_bf16(tensor_name, [length])
    with Path(destination).open("xb") as output:
        for start in range(0, length, ROWS_PER_CHUNK * BLOCK):
            end = min(length, start + ROWS_PER_CHUNK * BLOCK)
            values = np.array(raw[start:end], dtype=np.uint32, copy=True)
            values <<= 16
            floats = values.view(np.float32)
            if not np.isfinite(floats).all():
                raise ValueError(f"{tensor_name}: non-finite BF16 values")
            floats.astype("<f4", copy=False).tofile(output)
    return {"tensor": tensor_name, "shape": [length], "bytes": length * 4}


def parse_layer_range(value):
    try:
        start, end = (int(part) for part in value.split(":", 1))
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("expected BEGIN:END") from exc
    if start < 0 or end <= start:
        raise argparse.ArgumentTypeError("expected a non-empty, non-negative layer range")
    return start, end


def build_jobs(source, layer_range, include_embed, include_head):
    start, end = layer_range
    config = source.model_config
    if start < 0 or end <= start or end > config["num_hidden_layers"]:
        raise ValueError(f"layer range must be within [0, {config['num_hidden_layers']})")
    if include_embed and start != 0:
        raise ValueError("--embed requires a layer range starting at 0")
    if include_head and end != config["num_hidden_layers"]:
        raise ValueError(f"--head requires a layer range ending at {config['num_hidden_layers']}")

    h = config["hidden_size"]
    inter = config["intermediate_size"]
    kv_dim = config["num_key_value_heads"] * (h // config["num_attention_heads"])
    jobs = []
    for layer in range(start, end):
        prefix = f"model.layers.{layer}."
        output = Path(f"layer_{layer}")
        projections = (
            ("self_attn.q_proj.weight", "q_proj.bin", (h, h)),
            ("self_attn.k_proj.weight", "k_proj.bin", (kv_dim, h)),
            ("self_attn.v_proj.weight", "v_proj.bin", (kv_dim, h)),
            ("self_attn.o_proj.weight", "o_proj.bin", (h, h)),
            ("mlp.gate_proj.weight", "gate_proj.bin", (inter, h)),
            ("mlp.up_proj.weight", "up_proj.bin", (inter, h)),
            ("mlp.down_proj.weight", "down_proj.bin", (h, inter)),
        )
        for name, file_name, shape in projections:
            jobs.append(("int4", prefix + name, shape, output / file_name))

        vectors = (
            ("input_layernorm.weight", "input_layernorm_weight.bin", h),
            ("post_attention_layernorm.weight", "post_attention_layernorm_weight.bin", h),
            ("self_attn.q_proj.bias", "self_attn_q_proj_bias.bin", h),
            ("self_attn.k_proj.bias", "self_attn_k_proj_bias.bin", kv_dim),
            ("self_attn.v_proj.bias", "self_attn_v_proj_bias.bin", kv_dim),
        )
        for name, file_name, length in vectors:
            jobs.append(("f32", prefix + name, (length,), output / file_name))

    if include_embed:
        jobs.append(
            (
                "bf16",
                "model.embed_tokens.weight",
                (config["vocab_size"], h),
                Path("embed_tokens_bf16.bin"),
            )
        )
    if include_head:
        jobs.append(
            (
                "int4",
                "lm_head.weight",
                (config["vocab_size"], h),
                Path("lm_head_int4.bin"),
            )
        )
        jobs.append(
            (
                "f32",
                "model.norm.weight",
                (h,),
                Path("norm_fp32.bin"),
            )
        )

    for _, tensor_name, shape, _ in jobs:
        source.locate(tensor_name, shape)
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="HF checkpoint directory")
    parser.add_argument("--dest", required=True, help="new CPU-shard directory")
    parser.add_argument("--model-config", choices=MODELS, default="7b")
    parser.add_argument("--layers", required=True, type=parse_layer_range)
    parser.add_argument("--embed", action="store_true")
    parser.add_argument("--head", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if sys.byteorder != "little":
        raise RuntimeError("export requires a little-endian host")
    model_id, model_config = MODELS[args.model_config]
    source = SafetensorsSource(args.source, model_config)
    destination = Path(args.dest).resolve()
    if destination == source.source or source.source in destination.parents:
        raise ValueError("destination must not be inside the source checkpoint")

    jobs = build_jobs(source, args.layers, args.embed, args.head)
    total_bytes = sum(
        math.prod(shape) * (2 if kind == "bf16" else 4 if kind == "f32" else 0.625)
        for kind, _, shape, _ in jobs
    )
    print(
        f"plan layers={args.layers[0]}:{args.layers[1]} embed={args.embed} "
        f"head={args.head} tensors={len(jobs)} estimated_bytes={int(total_bytes)}"
    )
    if args.dry_run:
        return 0
    if destination.exists():
        raise FileExistsError(f"destination already exists: {destination}")
    destination.mkdir(parents=True, exist_ok=False)

    report = []
    for kind, tensor_name, shape, relative_path in jobs:
        output_path = destination / relative_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if kind == "int4":
            result = quantize_tensor(source, tensor_name, shape, output_path)
        elif kind == "bf16":
            result = copy_bf16_tensor(source, tensor_name, shape, output_path)
        else:
            result = write_f32_vector(source, tensor_name, shape[0], output_path)
        report.append({**result, "file": str(relative_path)})
        print(f"exported {tensor_name} -> {relative_path}")

    manifest = {
        "format": "littlebit-cpu",
        "format_version": 1,
        "model_id": model_id,
        "source": str(source.source),
        "model_config": model_config,
        "layer_range": list(args.layers),
        "owns_embeddings": args.embed,
        "owns_head": args.head,
        "quantization": {
            "weight": "signed_int4_offset8",
            "block_size": BLOCK,
            "block_bytes": BLOCK_BYTES,
            "rounding": "nearest_even",
        },
        "outputs": report,
    }
    manifest_path = destination / "export_manifest.json"
    with manifest_path.open("x") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    print(f"EXPORT_COMPLETE dir={destination} bytes={int(total_bytes)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
