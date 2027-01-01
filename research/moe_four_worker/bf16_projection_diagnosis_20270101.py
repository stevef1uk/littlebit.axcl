#!/usr/bin/env python3
"""Reproduce native discrepancies and compare isolated C++ reduction policies."""

import argparse
import ctypes
import hashlib
import json
import math
import platform
import sys

import numpy as np
import torch
import torch.nn.functional as F
import transformers

from bf16_final_gate_probe_20270101 import attention_run, route
from bf16_native_parity_20270101 import Native, describe, measure, words
from qwen3_checkpoint_demo import Checkpoint
from qwen3_layer_validation import build_trusted_layer, trusted_embeddings, trusted_tensor
from qwen3_multilayer_validation import trusted_run


VARIANTS = ("forward_fp32", "reverse_fp32", "two_lanes_fp32", "four_lanes_fp32",
            "eight_lanes_fp32", "forward_fp64_to_fp32", "forward_fma")
EXPECTED = [113, 77, 78, 40, 95, 45, 93, 16]


class Diagnosis(Native):
    def __init__(self, path):
        super().__init__(path)
        p = ctypes.c_void_p
        i = ctypes.c_int
        self.lib.diagnosis_linear.argtypes = [p, p, p, p, i, i, i]
        self.lib.diagnosis_linear.restype = None

    def variant(self, value, weight, variant, return_accumulator=False):
        a, b = words(value), words(weight)
        output = np.empty((1, b.shape[0]), dtype=np.uint16)
        accumulator = np.empty(b.shape[0], dtype=np.float64)
        self.lib.diagnosis_linear(self.ptr(a), self.ptr(b), self.ptr(output),
                                  self.ptr(accumulator), b.shape[0], b.shape[1],
                                  VARIANTS.index(variant))
        if return_accumulator:
            return accumulator
        return torch.from_numpy(output).view(torch.bfloat16)


def digest(tensor):
    return hashlib.sha256(words(tensor).tobytes()).hexdigest()


def difference_details(actual, reference, x, weight):
    indices = torch.nonzero(
        actual.reshape(-1).view(torch.int16) != reference.reshape(-1).view(torch.int16)
    ).reshape(-1).tolist()
    details = []
    for index in indices:
        av = float(actual.reshape(-1)[index])
        rv = float(reference.reshape(-1)[index])
        exact = math.fsum(float(a) * float(b) for a, b in
                          zip(x.float().reshape(-1).tolist(), weight[index].float().tolist()))
        details.append({
            "output_index": index,
            "native_bf16": av,
            "reference_bf16": rv,
            "native_bits_hex": f"{int(words(actual).reshape(-1)[index]):04x}",
            "reference_bits_hex": f"{int(words(reference).reshape(-1)[index]):04x}",
            "exact_dot_fsum_float64": exact,
            "midpoint": (av + rv) / 2.0,
            "exact_dot_minus_midpoint": exact - (av + rv) / 2.0,
        })
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("native_library")
    parser.add_argument("diagnosis_library")
    parser.add_argument("contraction_off_library")
    parser.add_argument("contraction_fast_library")
    parser.add_argument("prior_result")
    parser.add_argument("output")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if torch.__version__ != "2.8.0+cu128" or transformers.__version__ != "4.55.0":
        raise RuntimeError("pinned PyTorch or Transformers version is unavailable")
    native = Native(args.native_library)
    diagnostic = Diagnosis(args.diagnosis_library)
    contraction_off = Diagnosis(args.contraction_off_library)
    contraction_fast = Diagnosis(args.contraction_fast_library)
    checkpoint = Checkpoint(args.checkpoint)
    with open(args.prior_result, encoding="utf-8") as file:
        prior = json.load(file)
    result = {
        "scope": "one regenerated layer-2 token; isolated C++ experimental implementations",
        "environment": {
            "python": sys.version, "numpy": np.__version__, "torch": torch.__version__,
            "transformers": transformers.__version__, "torch_build": torch.__config__.show(),
            "cpu": prior["environment"]["cpu"], "machine": platform.machine(),
            "platform": platform.platform(), "mkldnn_enabled": torch.backends.mkldnn.enabled,
            "threads": torch.get_num_threads(), "original_native_library": args.native_library,
            "original_native_build": prior["environment"]["native_build_flags"],
            "original_compiler": prior["environment"]["compiler"],
            "diagnosis_build": "-std=c++17 -O2 -ffp-contract=off -fPIC -shared",
            "contraction_off_build": "-std=c++17 -O2 -march=native -ffp-contract=off -fPIC -shared",
            "contraction_fast_build": "-std=c++17 -O2 -march=native -ffp-contract=fast -fPIC -shared",
        },
        "baseline_source": args.prior_result,
        "variants": list(VARIANTS) + ["march_native_contract_off", "march_native_contract_fast"],
        "comparison": {},
        "diagnosis": {},
    }
    with torch.inference_mode():
        x = trusted_embeddings(checkpoint, [151644, 872, 198]).unsqueeze(0).to(torch.bfloat16)
        for layer_index in (0, 1):
            x, _, _, _, _ = trusted_run(checkpoint, layer_index, x, [17, 18, 19],
                                        [True, True, True], torch.bfloat16)
        layer, rotary = build_trusted_layer(checkpoint, 2, torch.bfloat16)
        captures = attention_run(layer, rotary, x)
        post = captures["post_norm"][:, 0, :].contiguous()
        logits = captures["logits"][0, 0].contiguous()
        hashes = {
            "layer_2_input_token_0_bf16": digest(x[:, 0, :]),
            "post_norm_token_0_bf16": digest(post),
            "router_logits_token_0_bf16": digest(logits),
        }
        if hashes != prior["regenerated_tensor_sha256"]:
            raise RuntimeError("regenerated input does not match the previous experiment")
        result["regenerated_tensor_sha256"] = hashes
        indices, route_weights, reference_probabilities = route(logits)
        nprob, native_indices, native_weights = native.route(logits)
        router_weight = layer.mlp.gate.weight.detach().contiguous()
        native_logits = native.linear(post, router_weight).reshape(-1)
        _, native_from_logits, _ = native.route(native_logits)
        if indices.tolist() != EXPECTED or native_indices.tolist() != EXPECTED:
            raise RuntimeError("reference or native routing failed to reproduce the original case")
        if native_from_logits.tolist() != EXPECTED:
            raise RuntimeError("native logits no longer reproduce the selected route")
        result["routing"] = {
            "reference": indices.tolist(), "native": native_indices.tolist(),
            "native_on_native_logits": native_from_logits.tolist(),
            "bf16_logits_16_42": logits[[16, 42]].float().tolist(),
            "native_weights_vs_reference": measure(native_weights, route_weights, describe(logits)),
        }
        raw = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16).float()
        raw = raw[torch.isfinite(raw)]
        lower = torch.arange(0x7f7f, dtype=torch.int32)
        positive = lower.to(torch.uint16).view(torch.bfloat16).float()
        following = (lower + 1).to(torch.uint16).view(torch.bfloat16).float()
        midpoint = ((positive.double() + following.double()) * 0.5).float()
        midpoint = midpoint[torch.isfinite(midpoint)]
        samples = torch.cat((raw, midpoint, -midpoint,
                             torch.nextafter(midpoint, torch.full_like(midpoint, float("inf"))),
                             torch.nextafter(midpoint, torch.full_like(midpoint, float("-inf")))))
        result["unchanged_operations"] = {
            "conversion": measure(diagnostic.convert(samples), samples.to(torch.bfloat16), describe(samples)),
            "router_logits": measure(native_logits, logits, describe(post, router_weight)),
            "router_softmax": measure(nprob, reference_probabilities, describe(logits)),
            "router_weights": measure(native_weights, route_weights, describe(logits)),
        }
        for name, value, norm in (
            ("input_rmsnorm", x[:, 0, :].contiguous(), layer.input_layernorm),
            ("post_attention_rmsnorm", captures["residual"][:, 0, :].contiguous(),
             layer.post_attention_layernorm),
        ):
            result["unchanged_operations"][name] = measure(
                diagnostic.rms(value, norm.weight.detach().contiguous(), norm.variance_epsilon),
                norm(value), describe(value, norm.weight))
        all_variants = ("native_baseline", *VARIANTS, "march_native_contract_off",
                        "march_native_contract_fast")
        aggregate = {name: torch.zeros_like(post) for name in all_variants}
        reference_aggregate = torch.zeros_like(post)
        isolated_aggregate = torch.zeros_like(post)
        for expert in sorted(EXPECTED):
            prefix = f"model.layers.2.mlp.experts.{expert}"
            matrices = {
                name: trusted_tensor(checkpoint, f"{prefix}.{name}_proj.weight", shape, torch.bfloat16)
                for name, shape in (("gate", (768, 2048)), ("up", (768, 2048)),
                                    ("down", (2048, 768)))
            }
            for name, matrix in matrices.items():
                getattr(layer.mlp.experts[expert], f"{name}_proj").weight = torch.nn.Parameter(
                    matrix, requires_grad=False)
            weight = route_weights[EXPECTED.index(expert):EXPECTED.index(expert) + 1].contiguous()
            rg = F.linear(post, matrices["gate"])
            ru = F.linear(post, matrices["up"])
            rs = F.silu(rg)
            rp = rs * ru
            rd = F.linear(rp, matrices["down"])
            rw = rd * weight
            reference_aggregate += rw
            isolated_aggregate = native.binary("add", isolated_aggregate, rw)
            expert_result = {}
            for name in all_variants:
                if name == "native_baseline":
                    linear = native.linear
                elif name == "march_native_contract_off":
                    linear = lambda v, w: contraction_off.variant(v, w, "forward_fp32")
                elif name == "march_native_contract_fast":
                    linear = lambda v, w: contraction_fast.variant(v, w, "forward_fp32")
                else:
                    linear = lambda v, w, variant=name: diagnostic.variant(v, w, variant)
                gate = linear(post, matrices["gate"])
                up = linear(post, matrices["up"])
                isolated_down = linear(rp, matrices["down"])
                silu = native.silu(rg)
                product = native.binary("mul", rs, ru)
                weighted = native.binary("mul", rd, weight, scalar=True)
                full_silu = native.silu(gate)
                full_product = native.binary("mul", full_silu, up)
                full_down = linear(full_product, matrices["down"])
                full_weighted = native.binary("mul", full_down, weight, scalar=True)
                aggregate[name] = native.binary("add", aggregate[name], full_weighted)
                expert_result[name] = {
                    "gate": measure(gate, rg, describe(post, matrices["gate"])),
                    "up": measure(up, ru, describe(post, matrices["up"])),
                    "silu_isolated": measure(silu, rs, describe(rg)),
                    "product_isolated": measure(product, rp, describe(rs, ru)),
                    "down_isolated": measure(isolated_down, rd, describe(rp, matrices["down"])),
                    "weight_isolated": measure(weighted, rw, describe(rd, weight)),
                    "full_weighted": measure(full_weighted, rw, describe(post, weight)),
                }
            if expert == 95:
                up_native = native.linear(post, matrices["up"])
                down_native = native.linear(rp, matrices["down"])
                result["diagnosis"]["expert_95"] = {
                    "up_input_sha256": digest(post),
                    "up_weight_sha256": digest(matrices["up"]),
                    "down_input_sha256": digest(rp),
                    "down_weight_sha256": digest(matrices["down"]),
                    "up_differences": difference_details(up_native, ru, post, matrices["up"]),
                    "down_differences": difference_details(down_native, rd, rp, matrices["down"]),
                }
                for projection, value, ref in (("up", post, ru), ("down", rp, rd)):
                    details = result["diagnosis"]["expert_95"][projection + "_differences"]
                    for detail in details:
                        index = detail["output_index"]
                        row = matrices[projection][index:index + 1]
                        detail["native_accumulators"] = {
                            variant: float(diagnostic.variant(value, row, variant, True)[0])
                            for variant in VARIANTS
                        }
                        detail["native_accumulators"]["march_native_contract_off"] = float(
                            contraction_off.variant(value, row, "forward_fp32", True)[0])
                        detail["native_accumulators"]["march_native_contract_fast"] = float(
                            contraction_fast.variant(value, row, "forward_fp32", True)[0])
                        detail["fp32_pytorch_linear"] = float(F.linear(value.float(), row.float())[0, 0])
                with torch.backends.mkldnn.flags(enabled=False):
                    off_up = F.linear(post, matrices["up"])
                    off_down = F.linear(rp, matrices["down"])
                result["diagnosis"]["expert_95"]["mkldnn_disabled_vs_default"] = {
                    "up": measure(off_up, ru, describe(post, matrices["up"])),
                    "down": measure(off_down, rd, describe(rp, matrices["down"])),
                }
            result["comparison"][str(expert)] = expert_result
        actual_moe, _ = layer.mlp(post.unsqueeze(1))
        actual_moe = actual_moe[:, 0, :]
        if not torch.equal(reference_aggregate, actual_moe):
            raise RuntimeError("manual reference aggregate differs from Transformers")
        result["unchanged_operations"]["aggregate_isolated"] = measure(
            isolated_aggregate, reference_aggregate, describe(post, route_weights))
        result["unchanged_operations"]["manual_reference_vs_transformers_moe"] = measure(
            reference_aggregate, actual_moe, describe(post, route_weights))
        result["aggregate"] = {
            name: measure(value, reference_aggregate, describe(post, route_weights))
            for name, value in aggregate.items()
        }
        for expert in EXPECTED:
            recorded = prior["comparisons"][f"expert_{expert}"]
            fresh = result["comparison"][str(expert)]["native_baseline"]
            for old, new in (("gate", "gate"), ("up", "up"), ("silu", "silu_isolated"),
                             ("product", "product_isolated"), ("down", "down_isolated"),
                             ("weighted", "weight_isolated"), ("full_expert_pipeline", "full_weighted")):
                if fresh[new]["different_bf16_bits"] != recorded[old]["different_bf16_bits"]:
                    raise RuntimeError(f"baseline mismatch: expert {expert} {old}")
        if result["aggregate"]["native_baseline"]["different_bf16_bits"] != 1:
            raise RuntimeError("baseline aggregate mismatch")
    with open(args.output, "x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps({
        "expert_95": result["diagnosis"]["expert_95"],
        "aggregate_different_bf16_bits": {
            name: entry["different_bf16_bits"] for name, entry in result["aggregate"].items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
