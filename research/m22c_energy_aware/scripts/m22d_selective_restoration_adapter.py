"""Actual selective-restoration model adapter.

The model loader follows evaluation/test_14b_fully_compressed.py but loads
original MLP weights only for the requested layers. Non-restored layers use
legacy HybridMLP at layer zero and streaming CompactMLP for layers 1-47.
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from torch import nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "evaluation"))
from hybrid_layer0 import HybridMLP
from runtime.compact_mlp import CompactMLP


MODEL = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"
COMPACT = ROOT / "models/littlebit_compact_v1"
DENSE_INT4 = ROOT / "research/m22c_energy_aware/results/m23_dense_int4_all"


class CachedArrays(dict):
    @property
    def files(self):
        return list(self.keys())

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class StreamingCompactMLP(nn.Module):
    def __init__(self, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.directory = COMPACT / f"layer_{layer_idx:02d}"
        with np.load(self.directory / "weights.npz", allow_pickle=False) as arrays:
            self.arrays = CachedArrays({name: arrays[name] for name in arrays.files})
        self.manifest = json.loads((self.directory / "manifest.json").read_text())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with patch("runtime.compact_mlp.np.load", return_value=self.arrays), \
             patch("runtime.compact_mlp.sha256",
                   return_value=self.manifest["weights_sha256"]):
            mlp = CompactMLP(self.directory, device=x.device).eval()
        result = mlp(x)
        del mlp
        return result


class CPUOutputHead(nn.Module):
    def __init__(self, head: nn.Module):
        super().__init__()
        self.head = head.to("cpu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x.to("cpu")).to(x.device)


class OffloadedOriginalMLP(nn.Module):
    """Keep a restored BF16 MLP on CPU and move only its active layer."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner.to("cpu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.inner.to(x.device)
        try:
            return self.inner(x)
        finally:
            self.inner.to("cpu")


class DenseINT4Projection(nn.Module):
    def __init__(self, arrays: dict[str, np.ndarray], name: str):
        super().__init__()
        self.packed = arrays[f"{name}_packed"]
        self.scales = arrays[f"{name}_scales"]

    def decoded(self, device: torch.device) -> torch.Tensor:
        packed = torch.from_numpy(self.packed.copy()).to(device)
        scales = torch.from_numpy(self.scales.copy()).to(device).float()
        low = (packed & 15).to(torch.int16)
        high = (packed >> 4).to(torch.int16)
        codes = torch.stack((low, high), dim=-1).reshape(
            self.packed.shape[0], self.scales.shape[1], 32
        )
        codes = torch.where(codes >= 8, codes - 16, codes)
        return (codes.float() * scales.unsqueeze(-1)).reshape(
            self.packed.shape[0], -1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.float() @ self.decoded(x.device).T


class DenseINT4MLP(nn.Module):
    def __init__(self, layer_idx: int):
        super().__init__()
        directory = DENSE_INT4 / f"layer_{layer_idx:02d}"
        manifest = json.loads((directory / "manifest.json").read_text())
        with np.load(directory / "weights.npz", allow_pickle=False) as arrays:
            self.gate = DenseINT4Projection(
                {name: arrays[name] for name in arrays.files}, "gate"
            )
            self.up = DenseINT4Projection(
                {name: arrays[name] for name in arrays.files}, "up"
            )
            self.down = DenseINT4Projection(
                {name: arrays[name] for name in arrays.files}, "down"
            )
        self.layer_idx = layer_idx
        self.manifest = manifest

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.gate(x)) * self.up(x)
        return self.down(hidden).to(x.dtype)


def parse_layer_spec(spec: str) -> frozenset[int]:
    layers: set[int] = set()
    for part in spec.split(","):
        if "-" in part:
            start, end = (int(value) for value in part.split("-", 1))
            layers.update(range(min(start, end), max(start, end) + 1))
        elif part:
            layers.add(int(part))
    if not layers.issubset(set(range(48))):
        raise ValueError(f"layer selection outside 0..47: {sorted(layers)}")
    return frozenset(layers)


def build(
    restored_layers: frozenset[int],
    device: str = "cuda:0",
    dense_int4_layers: frozenset[int] = frozenset(),
) -> nn.Module:
    if not restored_layers.issubset(set(range(48))):
        raise ValueError("restored_layers must contain only layers 0..47")
    if not dense_int4_layers.issubset(restored_layers):
        raise ValueError("dense_int4_layers must be a subset of restored_layers")
    target = torch.device(device)
    if target.type != "cuda":
        raise ValueError("full-model construction requires an explicit CUDA device")
    config = AutoConfig.from_pretrained(MODEL, local_files_only=True)
    config._attn_implementation = "eager"
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(
            config, torch_dtype=torch.bfloat16, attn_implementation="eager"
        )
    for index, layer in enumerate(model.model.layers):
        if index not in restored_layers:
            layer.mlp = nn.Identity()

    weight_map = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    expected = set()
    loaded = set()
    for name in weight_map:
        is_mlp = ".mlp." in name
        if is_mlp:
            prefix = name.split(".mlp.", 1)[0]
            layer_index = int(prefix.rsplit("layers.", 1)[1])
            if layer_index not in restored_layers or layer_index in dense_int4_layers:
                continue
        expected.add(name)
    for shard in sorted(set(weight_map.values())):
        with safe_open(str(MODEL / shard), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name not in expected:
                    continue
                module_name, parameter_name = name.rsplit(".", 1)
                module = model.get_submodule(module_name)
                load_device = target
                if ".mlp." in name:
                    layer_index = int(name.split(".layers.", 1)[1].split(".", 1)[0])
                    if layer_index in restored_layers and layer_index != 0:
                        load_device = torch.device("cpu")
                tensor = handle.get_tensor(name).to(
                    device=load_device, dtype=torch.bfloat16
                )
                setattr(module, parameter_name, nn.Parameter(tensor, requires_grad=False))
                loaded.add(name)
    if loaded != expected:
        raise RuntimeError(f"checkpoint load mismatch: missing={sorted(expected - loaded)[:3]}")

    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
    model.model.rotary_emb = Qwen2RotaryEmbedding(config=config, device=target)
    model.model.rotary_emb.to(target)
    model.lm_head = CPUOutputHead(model.lm_head)

    if 0 not in restored_layers:
        import hybrid_layer0
        hybrid_layer0.ROOT = ROOT
        model.model.layers[0].mlp = HybridMLP(target).eval()
    for index in sorted(restored_layers - dense_int4_layers - {0}):
        model.model.layers[index].mlp = OffloadedOriginalMLP(
            model.model.layers[index].mlp
        ).eval()
    for index in range(1, 48):
        if index not in restored_layers:
            model.model.layers[index].mlp = StreamingCompactMLP(index)
    for index in sorted(dense_int4_layers):
        model.model.layers[index].mlp = DenseINT4MLP(index).eval()
    model.eval()
    gc.collect()
    return model


def build_original(device: str = "cuda:0") -> nn.Module:
    return build(frozenset(range(48)), device=device)


def teacher_forced_logits(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    device = next(parameter for parameter in model.parameters() if not parameter.is_meta).device
    with torch.inference_mode():
        return model(input_ids.to(device), use_cache=False).logits
