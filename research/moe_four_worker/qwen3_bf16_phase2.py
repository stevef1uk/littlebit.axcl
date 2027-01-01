#!/usr/bin/env python3
"""Phase-2 instrumented Transformers BF16/FP32 reference characterization."""

import argparse
import json
import pathlib

import numpy as np
import torch
import transformers
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    apply_rotary_pos_emb,
    repeat_kv,
)

from qwen3_checkpoint_demo import Checkpoint
from qwen3_layer_validation import (
    build_trusted_layer,
    causal_mask,
    set_parameter,
    trusted_embeddings,
    trusted_tensor,
)
from qwen3_multilayer_validation import trusted_run


def metrics(actual, expected):
    if actual.shape != expected.shape:
        return {
            "dtype_actual": str(actual.dtype),
            "dtype_expected": str(expected.dtype),
            "shape_actual": list(actual.shape),
            "shape_expected": list(expected.shape),
            "shape_mismatch": True,
        }
    a = actual.detach().float().cpu().numpy()
    b = expected.detach().float().cpu().numpy()
    finite = np.isfinite(a) & np.isfinite(b)
    if not finite.any():
        return {
            "dtype_actual": str(actual.dtype),
            "dtype_expected": str(expected.dtype),
            "shape": list(actual.shape),
            "max_abs": None,
            "max_relative": None,
            "rms": None,
            "different_elements": int(np.count_nonzero(~finite)),
            "actual_nonfinite": int(np.count_nonzero(~np.isfinite(a))),
            "expected_nonfinite": int(np.count_nonzero(~np.isfinite(b))),
        }
    ad = a.astype(np.float64)
    bd = b.astype(np.float64)
    af = ad[finite]
    bf = bd[finite]
    difference = np.abs(af - bf)
    denom = np.maximum(np.abs(bf), np.finfo(np.float64).tiny)
    return {
        "dtype_actual": str(actual.dtype),
        "dtype_expected": str(expected.dtype),
        "shape": list(actual.shape),
        "max_abs": float(difference.max()),
        "max_relative": float(np.max(difference / denom)),
        "rms": float(np.sqrt(np.mean(difference * difference))),
        "different_elements": int(np.count_nonzero(difference)),
        "actual_nonfinite": int(np.count_nonzero(~np.isfinite(a))),
        "expected_nonfinite": int(np.count_nonzero(~np.isfinite(b))),
    }


def tensor_summary(name, actual, expected, captures):
    captures[name] = metrics(actual, expected)


def load_experts(checkpoint, layer_index, layer, dtype):
    config = checkpoint.config
    used = set()
    prefix = f"model.layers.{layer_index}"
    for expert_idx, expert in enumerate(layer.mlp.experts):
        gate_name = f"{prefix}.mlp.experts.{expert_idx}.gate_proj.weight"
        up_name = f"{prefix}.mlp.experts.{expert_idx}.up_proj.weight"
        down_name = f"{prefix}.mlp.experts.{expert_idx}.down_proj.weight"
        expert.gate_proj.weight = torch.nn.Parameter(
            trusted_tensor(checkpoint, gate_name,
                           (config["moe_intermediate_size"], config["hidden_size"]), dtype),
            requires_grad=False,
        )
        expert.up_proj.weight = torch.nn.Parameter(
            trusted_tensor(checkpoint, up_name,
                           (config["moe_intermediate_size"], config["hidden_size"]), dtype),
            requires_grad=False,
        )
        expert.down_proj.weight = torch.nn.Parameter(
            trusted_tensor(checkpoint, down_name,
                           (config["hidden_size"], config["moe_intermediate_size"]), dtype),
            requires_grad=False,
        )
    return used


def expert_hooks(layer, captures, mode):
    handles = []

    def moe_hook(_module, args, result):
        output, logits = result
        captures[mode]["router_logits"] = logits.detach()
        probabilities = torch.softmax(logits.float(), dim=-1)
        weights, indices = torch.topk(probabilities, layer.mlp.top_k, dim=-1)
        if layer.mlp.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        captures[mode]["router_probabilities_full"] = probabilities.to(logits.dtype).detach()
        captures[mode]["router_probabilities"] = weights.to(logits.dtype).detach()
        captures[mode]["topk_indices"] = indices.detach()
        captures[mode]["expert_aggregation"] = output.detach()

    handles.append(layer.mlp.register_forward_hook(moe_hook))
    for expert_idx, expert in enumerate(layer.mlp.experts):
        def gate_hook(_module, _args, output, index=expert_idx):
            captures[mode].setdefault("expert_gate", {})[index] = output.detach()

        def up_hook(_module, _args, output, index=expert_idx):
            captures[mode].setdefault("expert_up", {})[index] = output.detach()
            gate_output = captures[mode].setdefault("expert_gate", {}).get(index)
            if gate_output is not None:
                captures[mode].setdefault("expert_act", {})[index] = (
                    torch.nn.functional.silu(gate_output).detach()
                )
                captures[mode].setdefault("expert_product", {})[index] = (
                    torch.nn.functional.silu(gate_output) * output
                ).detach()

        def down_hook(_module, args, output, index=expert_idx):
            captures[mode].setdefault("expert_down", {})[index] = output.detach()

        handles.append(expert.gate_proj.register_forward_hook(gate_hook))
        handles.append(expert.up_proj.register_forward_hook(up_hook))
        handles.append(expert.down_proj.register_forward_hook(down_hook))
    return handles


def run_reference(checkpoint, layer_index, input_tensor, positions, valid, dtype, cache=None):
    layer, rotary = build_trusted_layer(checkpoint, layer_index, dtype)
    load_experts(checkpoint, layer_index, layer, dtype)
    layer.eval()
    position_ids = torch.tensor([positions], dtype=torch.long)
    mask = causal_mask(len(positions), valid).to(dtype)

    captures = {}
    handles = []

    def norm_hook(name):
        def hook(module, args):
            hidden = args[0].detach()
            variance = hidden.float().pow(2).mean(-1, keepdim=True)
            captures[f"{name}_variance"] = variance
        return hook

    handles.append(layer.input_layernorm.register_forward_pre_hook(norm_hook("input_norm")))
    handles.append(layer.post_attention_layernorm.register_forward_pre_hook(norm_hook("post_norm")))
    handles.append(layer.self_attn.q_norm.register_forward_pre_hook(norm_hook("q_norm")))
    handles.append(layer.self_attn.k_norm.register_forward_pre_hook(norm_hook("k_norm")))

    def norm_output_hook(name):
        def hook(_module, _args, output):
            captures[f"{name}_output"] = output.detach()
        return hook

    handles.append(layer.input_layernorm.register_forward_hook(norm_output_hook("input_norm")))
    handles.append(layer.post_attention_layernorm.register_forward_hook(norm_output_hook("post_norm")))
    handles.append(layer.self_attn.q_norm.register_forward_hook(norm_output_hook("q_norm")))
    handles.append(layer.self_attn.k_norm.register_forward_hook(norm_output_hook("k_norm")))

    handles.append(layer.self_attn.register_forward_hook(
        lambda _module, _args, result: captures.update(
            attention_probabilities=result[1].detach(),
            attention_output=result[0].detach(),
        )
    ))

    def projection_hook(name):
        def hook(_module, _args, output):
            captures[name] = output.detach()
        return hook

    for name, module in (
        ("q_proj", layer.self_attn.q_proj),
        ("k_proj", layer.self_attn.k_proj),
        ("v_proj", layer.self_attn.v_proj),
        ("attention_output", layer.self_attn.o_proj),
        ("router_logits_linear", layer.mlp.gate),
    ):
        handles.append(module.register_forward_hook(projection_hook(name)))

    expert_handles = expert_hooks(layer, {"mode": captures}, "mode")
    handles.extend(expert_handles)

    with torch.inference_mode():
        cos, sin = rotary(input_tensor, position_ids)
        captures["cos"] = cos.detach()
        captures["sin"] = sin.detach()
        output = layer(
            input_tensor,
            position_embeddings=(cos, sin),
            attention_mask=mask,
            past_key_value=cache,
        )

        config = checkpoint.config
        head_dim = config["head_dim"] if "head_dim" in config else (
            config["hidden_size"] // config["num_attention_heads"])
        num_heads = config["num_attention_heads"]
        num_kv_heads = config["num_key_value_heads"]
        sequence_length = len(positions)
        q = captures["q_norm_output"].view(1, sequence_length, num_heads, head_dim).transpose(1, 2)
        k = captures["k_norm_output"].view(1, sequence_length, num_kv_heads, head_dim).transpose(1, 2)
        v = captures["v_proj"].view(1, sequence_length, num_kv_heads, head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        captures["q_rope"] = q.detach()
        captures["k_rope"] = k.detach()
        repeated_k = repeat_kv(k, num_heads // num_kv_heads)
        repeated_v = repeat_kv(v, num_heads // num_kv_heads)
        logits = torch.matmul(q, repeated_k.transpose(2, 3)) * (head_dim ** -0.5)
        if mask is not None:
            logits = logits + mask[:, :, :, : repeated_k.shape[-2]]
        captures["attention_logits"] = logits.detach()
        probabilities = torch.softmax(logits, dim=-1, dtype=torch.float32).to(q.dtype)
        captures["attention_probabilities_manual"] = probabilities.detach()
        context = torch.matmul(probabilities, repeated_v)
        captures["attention_context"] = context.detach()
        captures["attention_residual"] = (input_tensor + captures["attention_output"]).detach()

    for handle in handles:
        handle.remove()

    norm_output = {
        "input_norm": captures.get("input_norm"),
        "q_norm": captures.get("q_norm"),
        "k_norm": captures.get("k_norm"),
        "post_norm": captures.get("post_norm"),
    }
    return output, captures, norm_output


def matrix_characterization():
    probes = {}
    cases = (
        ("512_square", (512, 512), (512, 512), (512, 512)),
        ("2048_by_768", (2048, 768), (768, 2048), (2048, 768)),
        ("4096_by_2048", (4096, 2048), (2048, 4096), (4096, 2048)),
    )
    for name, input_shape, matmul_weight_shape, linear_weight_shape in cases:
        probes[name] = {}
        for dtype in (torch.bfloat16, torch.float32):
            x = torch.ones(input_shape, dtype=dtype)
            mw = torch.ones(matmul_weight_shape, dtype=dtype)
            lw = torch.ones(linear_weight_shape, dtype=dtype)
            matmul = x @ mw
            linear = torch.nn.functional.linear(x, lw)
            probes[name][str(dtype)] = {
                "matmul_output_dtype": str(matmul.dtype),
                "linear_output_dtype": str(linear.dtype),
                "matmul_value": float(matmul.flatten()[0]),
                "linear_value": float(linear.flatten()[0]),
                "matmul_weight_dtype": str(mw.dtype),
                "linear_weight_dtype": str(lw.dtype),
                "input_dtype": str(x.dtype),
            }
    rounded = torch.zeros((), dtype=torch.bfloat16)
    for _ in range(512):
        rounded += torch.ones((), dtype=torch.bfloat16)
    probes["512_add_probe"] = {
        "bf16_round_each_add": float(rounded.item()),
        "fp32_exact_sum": 512.0,
    }
    return probes


def masked_cache_characterization(checkpoint):
    tokens = [151644, 872, 198]
    positions = [17, 18, 19]
    valid = [True, True, False]
    embedding = trusted_embeddings(checkpoint, tokens).unsqueeze(0).to(torch.bfloat16)
    result = {}
    for dtype in (torch.bfloat16, torch.float32):
        reference = embedding if dtype == torch.bfloat16 else embedding.float()
        cached_errors = []
        for layer_index in range(3):
            full, stages, selected, elapsed, hf_cached = trusted_run(
                checkpoint, layer_index, reference, positions, valid, dtype
            )
            cached_errors.append(metrics(hf_cached, full))
            reference = full
        cache = DynamicCache()
        layer, rotary = build_trusted_layer(checkpoint, 0, dtype)
        cache_key_dtypes = []
        cache_value_dtypes = []
        position_ids = torch.tensor([[17, 18, 19]], dtype=torch.long)
        mask = causal_mask(len(tokens), valid).to(dtype)
        load_experts(checkpoint, 0, layer, dtype)
        for token in range(len(tokens)):
            part = embedding[:, token:token + 1] if dtype == torch.bfloat16 else embedding.float()[:, token:token + 1]
            cos, sin = rotary(part, position_ids[:, token:token + 1])
            layer(
                part,
                position_embeddings=(cos, sin),
                attention_mask=mask[:, :, token:token + 1, : token + 1],
                past_key_value=cache,
            )
            cache_key_dtypes.append(str(cache.layers[0].keys.dtype))
            cache_value_dtypes.append(str(cache.layers[0].values.dtype))
        result[str(dtype)] = {
            "masked_cached_vs_full_per_layer": cached_errors,
            "cache_key_dtype_after_each_token": cache_key_dtypes,
            "cache_value_dtype_after_each_token": cache_value_dtypes,
            "cache_key_shape": list(cache.layers[0].keys.shape),
            "cache_value_shape": list(cache.layers[0].values.shape),
        }
    return result


def phase2_metrics(checkpoint, result_path):
    tokens = [151644, 872, 198]
    positions = [17, 18, 19]
    valid = [True, True, True]
    bf16_base = trusted_embeddings(checkpoint, tokens).unsqueeze(0).to(torch.bfloat16)

    report = {
        "reference": {
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "checkpoint": str(checkpoint.path),
            "device": "cpu",
        },
        "cases": {},
        "matrix_characterization": matrix_characterization(),
        "masked_cache_characterization": masked_cache_characterization(checkpoint),
    }

    bf16_input = bf16_base
    fp32_input = bf16_base.float()
    first_disagreements = []

    for layer_index in range(3):
        bf16_output, bf16, bf16_norm = run_reference(
            checkpoint, layer_index, bf16_input, positions, valid, torch.bfloat16
        )
        fp32_output, fp32, fp32_norm = run_reference(
            checkpoint, layer_index, fp32_input, positions, valid, torch.float32
        )
        same_input_fp32_output, same_input_fp32, _ = run_reference(
            checkpoint, layer_index, bf16_input.float(), positions, valid, torch.float32
        )

        # Compare BF16 stage outputs to FP32 stage tensors quantized where applicable.
        stage_names = (
            "q_proj", "k_proj", "v_proj", "q_norm_variance", "k_norm_variance",
            "attention_output", "router_logits_linear", "input_norm_variance",
            "post_norm_variance",
            "input_norm_output", "q_norm_output", "k_norm_output", "post_norm_output",
            "cos", "sin", "q_rope", "k_rope", "attention_logits",
            "attention_probabilities_manual", "attention_context",
            "attention_residual", "router_logits", "router_probabilities_full",
        )
        stage_metrics = {}
        for name in stage_names:
            if name in bf16 and name in fp32:
                try:
                    stage_metrics[name] = metrics(bf16[name], fp32[name].to(torch.bfloat16))
                except ValueError as error:
                    raise ValueError(f"stage={name} {error}") from error

        expert_metrics = {}
        for name in ("expert_gate", "expert_up", "expert_act", "expert_product",
                     "expert_down"):
            bf16_experts = bf16.get(name, {})
            fp32_experts = fp32.get(name, {})
            expert_metrics[name] = {}
            for expert_idx in sorted(set(bf16_experts) & set(fp32_experts)):
                expert_metrics[name][str(expert_idx)] = metrics(
                    bf16_experts[expert_idx],
                    fp32_experts[expert_idx].to(torch.bfloat16),
                )

        bf16_selected = bf16["topk_indices"].tolist()
        fp32_selected = fp32["topk_indices"].tolist()
        same_input_fp32_selected = same_input_fp32["topk_indices"].tolist()
        same_input_routing = []
        for token in range(len(tokens)):
            if set(bf16_selected[token]) != set(same_input_fp32_selected[token]):
                same_input_routing.append({
                    "token": token,
                    "bf16_indices": bf16_selected[token],
                    "fp32_indices": same_input_fp32_selected[token],
                })
        routing = []
        for token in range(len(tokens)):
            bf16_row = set(bf16_selected[token])
            fp32_row = set(fp32_selected[token])
            if bf16_row != fp32_row:
                candidates = sorted(bf16_row | fp32_row)
                b_logits = bf16["router_logits"][token].float()
                f_logits = fp32["router_logits"][token].float()
                routing.append({
                    "token": token,
                    "bf16_indices": bf16_selected[token],
                    "fp32_indices": fp32_selected[token],
                    "candidate_logits": [
                        {"expert": expert,
                         "bf16": float(b_logits[expert]),
                         "fp32": float(f_logits[expert])}
                        for expert in candidates
                    ],
                })
                first_disagreements.append({
                    "layer": layer_index,
                    "operation": "router_topk",
                    "token": token,
                    "bf16_indices": bf16_selected[token],
                    "fp32_indices": fp32_selected[token],
                })

        report["cases"][f"layer_{layer_index}"] = {
            "stage_metrics": stage_metrics,
            "expert_metrics": expert_metrics,
            "output": metrics(bf16_output, fp32_output.to(torch.bfloat16)),
            "routing_disagreements": routing,
            "same_bf16_input": {
                "output": metrics(bf16_output, same_input_fp32_output.to(torch.bfloat16)),
                "routing_disagreements": same_input_routing,
            },
            "bf16_input_dtype": str(bf16_input.dtype),
            "fp32_input_dtype": str(fp32_input.dtype),
        }
        bf16_input = bf16_output
        fp32_input = fp32_output

    report["first_divergence"] = first_disagreements
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path,
                        default=pathlib.Path(
                            "bf16_phase2_reference_20270101.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoint = Checkpoint(args.checkpoint)
    report = phase2_metrics(checkpoint, args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
