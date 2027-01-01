#!/usr/bin/env python3
"""Compare one checkpoint-backed Qwen3 MoE layer with NumPy."""

import argparse
import hashlib
import json
import math
import pathlib
import struct
import subprocess
import time

import numpy as np


CONFIG_SHA256 = "e2c8d8eea39471785cd93379d8b48241ad7dcda299013155dd02526e34a0de62"
INDEX_SHA256 = "8dde190b862c7c80ec7403c6495de00c60bbaf246ed479cee4506284989c584c"
REVISION = "b2cff646eb4bb1d68355c01b18ae02e7cf42d120"
HIDDEN = 2048
INTERMEDIATE = 768
EXPERTS = 128
TOP_K = 8
MAX_HEADER = 16 * 1024 * 1024


def verified_json(path, expected_hash):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"pinned metadata hash mismatch: {path.name}")
    return json.loads(data)


class Checkpoint:
    def __init__(self, path):
        self.path = pathlib.Path(path).resolve(strict=True)
        config = verified_json(self.path / "config.json", CONFIG_SHA256)
        index = verified_json(self.path / "model.safetensors.index.json", INDEX_SHA256)
        expected = {
            "model_type": "qwen3_moe",
            "hidden_size": HIDDEN,
            "moe_intermediate_size": INTERMEDIATE,
            "num_experts": EXPERTS,
            "num_experts_per_tok": TOP_K,
            "hidden_act": "silu",
            "norm_topk_prob": True,
        }
        for key, value in expected.items():
            if config.get(key) != value:
                raise ValueError(f"unexpected checkpoint configuration: {key}")
        self.config = config
        self.weights = index["weight_map"]
        self.headers = {}

    def location(self, name, shape):
        shard = self.weights[name]
        if pathlib.Path(shard).name != shard:
            raise ValueError("invalid shard filename")
        path = (self.path / shard).resolve(strict=True)
        if path.parent != self.path:
            raise ValueError("shard is outside checkpoint directory")
        if path not in self.headers:
            with path.open("rb") as file:
                prefix = file.read(8)
                if len(prefix) != 8:
                    raise ValueError("truncated safetensors header length")
                length = struct.unpack("<Q", prefix)[0]
                if length < 2 or length > MAX_HEADER:
                    raise ValueError("invalid safetensors header length")
                data = file.read(length)
                if len(data) != length:
                    raise ValueError("truncated safetensors header")
                self.headers[path] = (8 + length, json.loads(data))
        base, header = self.headers[path]
        metadata = header[name]
        if metadata["dtype"] != "BF16" or metadata["shape"] != list(shape):
            raise ValueError(f"unexpected tensor metadata: {name}")
        start, end = metadata["data_offsets"]
        count = math.prod(shape)
        if not isinstance(start, int) or not isinstance(end, int) or start < 0:
            raise ValueError(f"invalid tensor offsets: {name}")
        if end - start != count * 2 or base + end > path.stat().st_size:
            raise ValueError(f"tensor extends outside shard: {name}")
        return path, base + start


def read_bf16(location, shape):
    path, offset = location
    count = math.prod(shape)
    with path.open("rb") as file:
        file.seek(offset)
        words = np.fromfile(file, dtype="<u2", count=count)
    if words.size != count:
        raise ValueError("truncated tensor data")
    values = (words.astype(np.uint32) << 16).view(np.float32).reshape(shape)
    if not np.isfinite(values).all():
        raise ValueError("non-finite checkpoint tensor")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=pathlib.Path)
    parser.add_argument("driver", type=pathlib.Path)
    args = parser.parse_args()

    checkpoint = Checkpoint(args.checkpoint)
    activation = (
        np.sin(np.arange(HIDDEN, dtype=np.float32) * np.float32(0.013))
        * np.float32(0.1)
    ).astype(np.float32)
    router = read_bf16(
        checkpoint.location("model.layers.0.mlp.gate.weight", (EXPERTS, HIDDEN)),
        (EXPERTS, HIDDEN),
    )
    logits = router @ activation
    selected = sorted(range(EXPERTS), key=lambda expert: (-float(logits[expert]), expert))[:TOP_K]
    maximum = max(float(logits[expert]) for expert in selected)
    scales = {expert: math.exp(float(logits[expert]) - maximum) for expert in selected}
    total = sum(scales.values())
    weights = {expert: np.float32(scales[expert] / total) for expert in selected}
    selected.sort()
    owners = [expert % 4 for expert in range(EXPERTS)]

    locations = {}
    reference = np.zeros(HIDDEN, dtype=np.float32)
    ref_begin = time.monotonic()
    for expert in selected:
        prefix = f"model.layers.0.mlp.experts.{expert}"
        locations[expert] = [
            checkpoint.location(f"{prefix}.gate_proj.weight", (INTERMEDIATE, HIDDEN)),
            checkpoint.location(f"{prefix}.up_proj.weight", (INTERMEDIATE, HIDDEN)),
            checkpoint.location(f"{prefix}.down_proj.weight", (HIDDEN, INTERMEDIATE)),
        ]
        gate = read_bf16(locations[expert][0], (INTERMEDIATE, HIDDEN)) @ activation
        up = read_bf16(locations[expert][1], (INTERMEDIATE, HIDDEN)) @ activation
        down = read_bf16(locations[expert][2], (HIDDEN, INTERMEDIATE))
        gated = (gate / (np.float32(1) + np.exp(-gate))) * up
        reference += weights[expert] * (down @ gated)
    reference_seconds = time.monotonic() - ref_begin

    lines = [f"{HIDDEN} {INTERMEDIATE} {EXPERTS} {TOP_K} {len(selected)}"]
    lines.append(" ".join(format(float(value), ".9g") for value in activation))
    lines.append(" ".join(format(float(value), ".9g") for value in logits))
    lines.append(" ".join(str(owner) for owner in owners))
    for expert in selected:
        lines.append(str(expert))
        for path, offset in locations[expert]:
            lines.append(f"{json.dumps(str(path), ensure_ascii=False)} {offset}")
    process = subprocess.run(
        [str(args.driver.resolve(strict=True))],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=False,
    )
    if process.returncode:
        raise RuntimeError(f"checkpoint driver failed ({process.returncode}): {process.stderr}")
    fields = {}
    for line in process.stdout.splitlines():
        key, *values = line.split()
        fields[key] = values
    result = np.asarray([float(value) for value in fields["output"]], dtype=np.float32)
    if result.shape != (HIDDEN,) or not np.isfinite(result).all():
        raise ValueError("invalid worker output")
    difference = np.abs(result - reference)
    max_error = float(np.max(difference))
    if not np.allclose(result, reference, rtol=0.0001, atol=0.000001):
        raise ValueError(f"NumPy reference mismatch: max absolute error {max_error}")
    print(f"revision={REVISION}")
    print(f"selected_experts={selected}")
    print(f"owner_counts={[sum(owners[e] == rank for e in selected) for rank in range(4)]}")
    print(f"numpy_reference_seconds_including_reads={reference_seconds:.6f}")
    for key in ("reference_seconds", "four_worker_seconds", "sent_bytes", "received_bytes"):
        print(f"{key}={fields[key][0]}")
    print(f"numpy_max_abs_error={max_error:.9g}")
    print(f"numpy_max_abs_value={float(np.max(np.abs(reference))):.9g}")
    print("numpy_reference_match=rtol:0.0001,atol:0.000001")


if __name__ == "__main__":
    main()
