#!/usr/bin/env python3
"""Checkpoint-backed, isolated scalar C++ versus pinned CPU BF16 reference."""

import argparse
import ctypes
import hashlib
import json
import platform
import subprocess
import sys

import numpy as np
import safetensors
import torch
import torch.nn.functional as F
import transformers

from bf16_final_gate_probe_20270101 import attention_run, route
from qwen3_checkpoint_demo import Checkpoint
from qwen3_layer_validation import build_trusted_layer, trusted_embeddings, trusted_tensor
from qwen3_multilayer_validation import trusted_run


def words(tensor):
    if tensor.dtype != torch.bfloat16:
        raise ValueError(f"expected BF16, got {tensor.dtype}")
    return tensor.contiguous().view(torch.uint16).numpy()


def tensor_from_words(array):
    return torch.from_numpy(array).view(torch.bfloat16)


def measure(actual, reference, inputs):
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise ValueError("comparison shape or dtype mismatch")
    if not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
        raise ValueError("nonfinite comparison")
    diff = actual.double() - reference.double()
    different = int(torch.count_nonzero(diff))
    result = {
        "inputs": inputs,
        "output_dtype": str(actual.dtype),
        "output_shape": list(actual.shape),
        "max_abs": float(diff.abs().max()),
        "rms": float(diff.square().mean().sqrt()),
        "different_elements": different,
        "exact_bf16_agreement": different == 0 if actual.dtype == torch.bfloat16 else None,
    }
    if actual.dtype == torch.bfloat16:
        result["different_bf16_bits"] = int(torch.count_nonzero(
            actual.contiguous().view(torch.int16) != reference.contiguous().view(torch.int16)
        ))
        result["exact_bf16_agreement"] = result["different_bf16_bits"] == 0
    return result


def describe(*tensors):
    return [{"dtype": str(t.dtype), "shape": list(t.shape)} for t in tensors]


class Native:
    def __init__(self, path):
        self.lib = ctypes.CDLL(path)
        p = ctypes.c_void_p
        i = ctypes.c_int
        self.lib.native_convert.argtypes = [p, p, i]
        self.lib.native_rms.argtypes = [p, p, p, i, ctypes.c_float]
        self.lib.native_linear.argtypes = [p, p, p, i, i]
        self.lib.native_silu.argtypes = [p, p, i]
        self.lib.native_mul.argtypes = [p, p, p, i, i]
        self.lib.native_add.argtypes = [p, p, p, i]
        self.lib.native_route.argtypes = [p, p, p, p, i, i]
        for name in ("convert", "rms", "linear", "silu", "mul", "add", "route"):
            getattr(self.lib, "native_" + name).restype = None

    @staticmethod
    def ptr(array):
        return array.ctypes.data_as(ctypes.c_void_p)

    def convert(self, value):
        a = value.contiguous().numpy()
        out = np.empty(a.shape, dtype=np.uint16)
        self.lib.native_convert(self.ptr(a), self.ptr(out), a.size)
        return tensor_from_words(out)

    def rms(self, value, weight, epsilon):
        a, b = words(value), words(weight)
        out = np.empty_like(a)
        self.lib.native_rms(self.ptr(a), self.ptr(b), self.ptr(out), a.size, epsilon)
        return tensor_from_words(out)

    def linear(self, value, weight):
        a, b = words(value), words(weight)
        out = np.empty((1, b.shape[0]), dtype=np.uint16)
        self.lib.native_linear(self.ptr(a), self.ptr(b), self.ptr(out), b.shape[0], b.shape[1])
        return tensor_from_words(out)

    def silu(self, value):
        a = words(value)
        out = np.empty_like(a)
        self.lib.native_silu(self.ptr(a), self.ptr(out), a.size)
        return tensor_from_words(out)

    def binary(self, operation, left, right, scalar=False):
        a, b = words(left), words(right)
        out = np.empty_like(a)
        args = [self.ptr(a), self.ptr(b), self.ptr(out), a.size]
        if operation == "mul":
            args.append(int(scalar))
        getattr(self.lib, "native_" + operation)(*args)
        return tensor_from_words(out)

    def route(self, logits):
        a = words(logits)
        probabilities = np.empty(a.size, dtype=np.float32)
        indices = np.empty(8, dtype=np.int64)
        weights = np.empty(8, dtype=np.uint16)
        self.lib.native_route(self.ptr(a), self.ptr(probabilities), self.ptr(indices),
                              self.ptr(weights), a.size, 8)
        return torch.from_numpy(probabilities), torch.from_numpy(indices), tensor_from_words(weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("library")
    parser.add_argument("output")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if transformers.__version__ != "4.55.0" or torch.__version__ != "2.8.0+cu128":
        raise RuntimeError("expected Transformers 4.55.0 and PyTorch 2.8.0+cu128")
    native = Native(args.library)
    checkpoint = Checkpoint(args.checkpoint)
    cpu = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo", encoding="utf-8")
               if line.startswith("model name"))
    result = {
        "environment": {
            "python": sys.version, "torch": torch.__version__, "transformers": transformers.__version__,
            "numpy": np.__version__, "safetensors": safetensors.__version__,
            "torch_build": torch.__config__.show(), "cpu": cpu, "machine": platform.machine(),
            "platform": platform.platform(), "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
            "libc": list(platform.libc_ver()),
            "mkldnn_enabled": torch.backends.mkldnn.enabled, "threads": torch.get_num_threads(),
            "compiler": subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
            "native_build_flags": "-std=c++17 -O2 -ffp-contract=off -fPIC -shared",
            "checkpoint": str(checkpoint.path), "checkpoint_revision": "b2cff646eb4bb1d68355c01b18ae02e7cf42d120",
            "tokens": [151644, 872, 198], "positions": [17, 18, 19], "layer": 2,
            "native_backend": "scalar C++ FP32 accumulation, libm and libstdc++",
            "router_topk": "value-only std::nth_element and std::sort; pinned PyTorch CPU algorithm for 128/8",
        },
        "comparisons": {},
        "decision": "NO-GO",
    }
    comparisons = result["comparisons"]
    with torch.inference_mode():
        x = trusted_embeddings(checkpoint, [151644, 872, 198]).unsqueeze(0).to(torch.bfloat16)
        for index in (0, 1):
            x, _, _, _, _ = trusted_run(checkpoint, index, x, [17, 18, 19],
                                        [True, True, True], torch.bfloat16)
        layer, rotary = build_trusted_layer(checkpoint, 2, torch.bfloat16)
        captured = attention_run(layer, rotary, x)
        post = captured["post_norm"][:, 0, :].contiguous()
        reference_logits = captured["logits"][0, 0].contiguous()
        result["regenerated_tensor_sha256"] = {
            "layer_2_input_token_0_bf16": hashlib.sha256(words(x[:, 0, :]).tobytes()).hexdigest(),
            "post_norm_token_0_bf16": hashlib.sha256(words(post).tobytes()).hexdigest(),
            "router_logits_token_0_bf16": hashlib.sha256(words(reference_logits).tobytes()).hexdigest(),
        }
        reference_indices, reference_weights, reference_probs = route(reference_logits)
        expected = [113, 77, 78, 40, 95, 45, 93, 16]
        if reference_indices.tolist() != expected or reference_logits[[16, 42]].float().tolist() != [-5.75, -5.75]:
            raise RuntimeError("regenerated reference did not reproduce the observed tie and routes")
        nprob, nindices, nweights = native.route(reference_logits)
        router_weight = layer.mlp.gate.weight.detach().contiguous()
        native_logits = native.linear(post, router_weight).reshape(-1)
        nprob2, nindices2, nweights2 = native.route(native_logits)
        comparisons["router_logits"] = measure(native_logits, reference_logits, describe(post, router_weight))
        comparisons["router_softmax_reference_logits"] = measure(nprob, reference_probs, describe(reference_logits))
        comparisons["router_weights_reference_logits"] = measure(nweights, reference_weights, describe(reference_logits))
        comparisons["router_weights_native_logits"] = measure(nweights2, reference_weights, describe(native_logits))
        result["routing"] = {
            "reference_logits_16_42": reference_logits[[16, 42]].float().tolist(),
            "native_logits_16_42": native_logits[[16, 42]].float().tolist(),
            "reference_order": reference_indices.tolist(), "native_on_reference_logits_order": nindices.tolist(),
            "native_on_native_logits_order": nindices2.tolist(),
            "reference_set": sorted(reference_indices.tolist()),
            "native_on_reference_logits_set": sorted(nindices.tolist()),
            "native_on_native_logits_set": sorted(nindices2.tolist()),
        }
        exact_route = set(nindices.tolist()) == set(expected) and set(nindices2.tolist()) == set(expected)
        if not exact_route:
            result["stop_reason"] = "native routing failed the exact observed top-k set"
        else:
            # Include every finite BF16 value and FP32 values immediately around adjacent midpoints.
            raw = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16).float()
            raw = raw[torch.isfinite(raw)]
            positive = torch.arange(0x7f7f, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16).float()
            following = (torch.arange(0x7f7f, dtype=torch.int32) + 1).to(torch.uint16).view(torch.bfloat16).float()
            midpoint = (positive.double() + following.double()).mul(0.5).float()
            midpoint = midpoint[torch.isfinite(midpoint)]
            samples = torch.cat((raw, midpoint, -midpoint,
                                 torch.nextafter(midpoint, torch.full_like(midpoint, float("inf"))),
                                 torch.nextafter(midpoint, torch.full_like(midpoint, float("-inf")))))
            comparisons["conversion"] = measure(native.convert(samples), samples.to(torch.bfloat16), describe(samples))
            for name, value, norm in (
                ("input_rmsnorm", x[:, 0, :].contiguous(), layer.input_layernorm),
                ("post_attention_rmsnorm", captured["residual"][:, 0, :].contiguous(),
                 layer.post_attention_layernorm),
            ):
                weight = norm.weight.detach().contiguous()
                comparisons[name] = measure(native.rms(value, weight, norm.variance_epsilon),
                                             norm(value), describe(value, weight))
            bf_aggregate = torch.zeros_like(post)
            native_aggregate = torch.zeros_like(post)
            isolated_aggregate = torch.zeros_like(post)
            for expert in sorted(expected):
                position = expected.index(expert)
                route_weight = reference_weights[position:position + 1].contiguous()
                prefix = f"model.layers.2.mlp.experts.{expert}"
                weights = {
                    name: trusted_tensor(checkpoint, f"{prefix}.{name}_proj.weight", shape, torch.bfloat16)
                    for name, shape in (("gate", (768, 2048)), ("up", (768, 2048)), ("down", (2048, 768)))
                }
                for name, weight in weights.items():
                    getattr(layer.mlp.experts[expert], f"{name}_proj").weight = torch.nn.Parameter(
                        weight, requires_grad=False
                    )
                rgate = F.linear(post, weights["gate"])
                rup = F.linear(post, weights["up"])
                rsilu = F.silu(rgate)
                rproduct = rsilu * rup
                rdown = F.linear(rproduct, weights["down"])
                rweighted = rdown * route_weight
                bf_aggregate = bf_aggregate + rweighted
                isolated_aggregate = native.binary("add", isolated_aggregate, rweighted)
                stages = {}
                for name, ref in (("gate", rgate), ("up", rup)):
                    stages[name] = measure(native.linear(post, weights[name]), ref, describe(post, weights[name]))
                stages["silu"] = measure(native.silu(rgate), rsilu, describe(rgate))
                stages["product"] = measure(native.binary("mul", rsilu, rup), rproduct, describe(rsilu, rup))
                stages["down"] = measure(native.linear(rproduct, weights["down"]), rdown,
                                          describe(rproduct, weights["down"]))
                stages["weighted"] = measure(native.binary("mul", rdown, route_weight, scalar=True),
                                              rweighted, describe(rdown, route_weight))
                ngate = native.linear(post, weights["gate"])
                nup = native.linear(post, weights["up"])
                nproduct = native.binary("mul", native.silu(ngate), nup)
                ndown = native.linear(nproduct, weights["down"])
                nweighted = native.binary("mul", ndown, route_weight, scalar=True)
                stages["full_expert_pipeline"] = measure(nweighted, rweighted, describe(post, route_weight))
                native_aggregate = native.binary("add", native_aggregate, nweighted)
                comparisons[f"expert_{expert}"] = stages
            actual_moe, _ = layer.mlp(post.unsqueeze(1))
            actual_moe = actual_moe[:, 0, :]
            comparisons["manual_reference_vs_transformers_moe"] = measure(
                bf_aggregate, actual_moe, describe(post, reference_weights))
            if not torch.equal(bf_aggregate, actual_moe):
                raise RuntimeError("manual BF16 reference aggregation differs from Transformers")
            comparisons["aggregate_isolated"] = measure(
                isolated_aggregate, bf_aggregate, describe(post, reference_weights))
            comparisons["aggregate_full_native_pipeline"] = measure(
                native_aggregate, bf_aggregate, describe(post, reference_weights))
            result["decision"] = "NO-GO"
            result["stop_reason"] = (
                "non-exact projections and full-pipeline aggregation require review; "
                "no independently justified numerical tolerance is approved"
            )
    with open(args.output, "x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps({"decision": result["decision"], "stop_reason": result["stop_reason"],
                      "routing": result["routing"]}, indent=2))


if __name__ == "__main__":
    main()
