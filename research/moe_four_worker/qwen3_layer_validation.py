#!/usr/bin/env python3
"""Validate one checkpoint-backed layer against Hugging Face Qwen3-MoE."""

import argparse
import pathlib
import time

import numpy as np
import torch
import transformers
from safetensors import safe_open
from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeDecoderLayer,
    Qwen3MoeRotaryEmbedding,
    apply_rotary_pos_emb,
)

from qwen3_checkpoint_demo import Checkpoint
from qwen3_layer import (
    attention_forward,
    embedding_rows,
    execute_layer,
    load_layer_weights,
    rms_norm,
    rotary,
    selected_experts,
    worker_run,
)


RTOL = 1e-4
ATOL = 1e-5


def trusted_tensor(checkpoint, name, shape, dtype=torch.float32):
    path, _ = checkpoint.location(name, shape)
    with safe_open(str(path), framework="pt", device="cpu") as file:
        return file.get_tensor(name).to(dtype)


def trusted_embeddings(checkpoint, token_ids):
    config = checkpoint.config
    name = "model.embed_tokens.weight"
    path, _ = checkpoint.location(name, (config["vocab_size"], config["hidden_size"]))
    with safe_open(str(path), framework="pt", device="cpu") as file:
        tensor = file.get_slice(name)
        return torch.cat([tensor[token : token + 1].to(torch.float32) for token in token_ids])


def set_parameter(module, value):
    module.weight = torch.nn.Parameter(value, requires_grad=False)


def build_trusted_layer(checkpoint, layer_index=0, dtype=torch.float32):
    config = Qwen3MoeConfig.from_dict(dict(checkpoint.config))
    config._attn_implementation = "eager"
    with torch.device("meta"):
        layer = Qwen3MoeDecoderLayer(config, layer_idx=layer_index)
    layer.eval()
    hidden = config.hidden_size
    head_dim = config.head_dim
    query = config.num_attention_heads * head_dim
    kv = config.num_key_value_heads * head_dim
    prefix = f"model.layers.{layer_index}"
    parameters = [
        (layer.input_layernorm, f"{prefix}.input_layernorm.weight", (hidden,)),
        (layer.post_attention_layernorm, f"{prefix}.post_attention_layernorm.weight", (hidden,)),
        (layer.self_attn.q_proj, f"{prefix}.self_attn.q_proj.weight", (query, hidden)),
        (layer.self_attn.k_proj, f"{prefix}.self_attn.k_proj.weight", (kv, hidden)),
        (layer.self_attn.v_proj, f"{prefix}.self_attn.v_proj.weight", (kv, hidden)),
        (layer.self_attn.o_proj, f"{prefix}.self_attn.o_proj.weight", (hidden, query)),
        (layer.self_attn.q_norm, f"{prefix}.self_attn.q_norm.weight", (head_dim,)),
        (layer.self_attn.k_norm, f"{prefix}.self_attn.k_norm.weight", (head_dim,)),
        (layer.mlp.gate, f"{prefix}.mlp.gate.weight", (config.num_experts, hidden)),
    ]
    for module, name, shape in parameters:
        set_parameter(module, trusted_tensor(checkpoint, name, shape, dtype))
    return layer, Qwen3MoeRotaryEmbedding(config, device="cpu")


def causal_mask(count, key_valid):
    allowed = np.tri(count, count, dtype=bool) & np.asarray(key_valid, dtype=bool)[None, :]
    if not np.all(np.any(allowed, axis=1)):
        raise ValueError("attention query has no valid causal key")
    bias = torch.full((1, 1, count, count), torch.finfo(torch.float32).min)
    bias[0, 0][torch.from_numpy(allowed)] = 0
    return bias


def compare(name, actual, expected, errors):
    actual = np.asarray(actual, dtype=np.float32)
    expected = np.asarray(expected, dtype=np.float32)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f"{name}: invalid shape or non-finite value")
    error = float(np.max(np.abs(actual - expected))) if actual.size else 0.0
    errors[name] = error
    if not np.allclose(actual, expected, rtol=RTOL, atol=ATOL):
        raise ValueError(f"{name}: numerical mismatch, max absolute error {error:.9g}")


def attach_hooks(layer, captures):
    def output(name):
        def capture(_module, _args, result):
            captures[name] = result.detach().clone()
        return capture

    def attention(_module, _args, result):
        captures["attention_output"] = result[0].detach().clone()
        captures["attention_probabilities"] = result[1].detach().clone()

    def context(_module, args):
        captures["attention_context"] = args[0].detach().clone()

    def post_norm(_module, args, result):
        captures["attention_residual"] = args[0].detach().clone()
        captures["post_norm"] = result.detach().clone()

    handles = [
        layer.input_layernorm.register_forward_hook(output("input_norm")),
        layer.self_attn.q_proj.register_forward_hook(output("q_proj")),
        layer.self_attn.k_proj.register_forward_hook(output("k_proj")),
        layer.self_attn.v_proj.register_forward_hook(output("v_proj")),
        layer.self_attn.q_norm.register_forward_hook(output("q_norm")),
        layer.self_attn.k_norm.register_forward_hook(output("k_norm")),
        layer.self_attn.o_proj.register_forward_pre_hook(context),
        layer.self_attn.register_forward_hook(attention),
        layer.post_attention_layernorm.register_forward_hook(post_norm),
        layer.mlp.gate.register_forward_hook(output("router_logits")),
    ]
    return handles


def run_case(checkpoint, driver, token_ids, positions, key_valid, label):
    config = checkpoint.config
    weights = load_layer_weights(checkpoint)
    embed_start = time.perf_counter()
    embedding = embedding_rows(checkpoint, token_ids)
    embed_seconds = time.perf_counter() - embed_start
    stages, timings = attention_forward(embedding, weights, config, positions, key_valid)
    errors = {}
    reference_embedding = trusted_embeddings(checkpoint, token_ids).unsqueeze(0)
    compare("embedding", embedding, reference_embedding[0].numpy(), errors)
    layer, reference_rotary = build_trusted_layer(checkpoint)
    position_tensor = torch.tensor([positions], dtype=torch.long)
    mask = causal_mask(len(token_ids), key_valid)

    with torch.inference_mode():
        pos = reference_rotary(reference_embedding, position_tensor)
        normalized = layer.input_layernorm(reference_embedding)
        attention, _ = layer.self_attn(normalized, position_embeddings=pos, attention_mask=mask)
        post_norm = layer.post_attention_layernorm(reference_embedding + attention)
        trusted_logits = layer.mlp.gate(post_norm)
        probabilities = torch.softmax(trusted_logits.float(), dim=-1)
        trusted_selected = torch.topk(probabilities, config["num_experts_per_tok"], dim=-1).indices[0]
        selected = selected_experts(stages["router_logits"], config["num_experts_per_tok"])
        for token, row in enumerate(selected):
            if set(row) != set(trusted_selected[token].tolist()):
                raise ValueError(f"expert selection mismatch for token {token}")
        used = sorted({expert for row in selected for expert in row})
        for expert in used:
            module = layer.mlp.experts[expert]
            prefix = f"model.layers.0.mlp.experts.{expert}"
            for projection, shape in (
                ("gate", (config["moe_intermediate_size"], config["hidden_size"])),
                ("up", (config["moe_intermediate_size"], config["hidden_size"])),
                ("down", (config["hidden_size"], config["moe_intermediate_size"])),
            ):
                set_parameter(
                    getattr(module, f"{projection}_proj"),
                    trusted_tensor(checkpoint, f"{prefix}.{projection}_proj.weight", shape),
                )
        captures = {}
        handles = attach_hooks(layer, captures)
        try:
            reference_begin = time.perf_counter()
            final_reference = layer(reference_embedding, position_embeddings=pos, attention_mask=mask)
            reference_seconds = time.perf_counter() - reference_begin
        finally:
            for handle in handles:
                handle.remove()
        q_rope, k_rope = apply_rotary_pos_emb(
            captures["q_norm"].transpose(1, 2), captures["k_norm"].transpose(1, 2), *pos
        )
        trusted_stages = {
            key: value[0].cpu().numpy()
            for key, value in captures.items()
            if key not in {"attention_probabilities", "router_logits"}
        }
        trusted_stages["attention_probabilities"] = captures["attention_probabilities"][0].cpu().numpy()
        trusted_stages["router_logits"] = captures["router_logits"].cpu().numpy().reshape(
            len(token_ids), config["num_experts"]
        )
        trusted_stages["q_rope"] = q_rope.transpose(1, 2)[0].cpu().numpy()
        trusted_stages["k_rope"] = k_rope.transpose(1, 2)[0].cpu().numpy()
        for key, expected in trusted_stages.items():
            compare(key, stages[key], expected, errors)
        for name, heads in (("q", config["num_attention_heads"]),
                            ("k", config["num_key_value_heads"])):
            trusted_projection = captures[f"{name}_proj"][0].cpu().numpy().reshape(
                len(token_ids), heads, config["head_dim"]
            )
            normalized_projection = rms_norm(
                trusted_projection, weights[f"{name}_norm"], config["rms_norm_eps"]
            )
            compare(f"diagnostic_{name}_norm_same_input", normalized_projection,
                    trusted_stages[f"{name}_norm"], errors)
            rotated = rotary(trusted_stages[f"{name}_norm"], positions, config["rope_theta"])
            compare(f"diagnostic_{name}_rope_same_input", rotated,
                    trusted_stages[f"{name}_rope"], errors)
        result, routes, fields, counts = worker_run(driver, checkpoint, stages, selected)
        for (token, expert), actual in routes.items():
            expected = layer.mlp.experts[expert](captures["post_norm"][:, token, :])[0].cpu().numpy()
            compare(f"expert_{token}_{expert}", actual, expected, errors)
        final = stages["attention_residual"] + result
        compare("final_layer_output", final, final_reference[0].cpu().numpy(), errors)
        pipeline_times = {}
        for mode in ("reference", "worker"):
            measured_final, _, _, _, _, _, measured_times = execute_layer(
                checkpoint, driver, token_ids, positions, key_valid, weights, mode=mode
            )
            pipeline_times[mode] = measured_times["pipeline_including_expert_load_and_ipc"]
            compare(f"full_pipeline_{mode}", measured_final, final_reference[0].cpu().numpy(),
                    errors)

    print(f"case={label} tokens={token_ids} positions={positions} key_valid={key_valid}")
    print(f"selected_experts={selected}")
    print(f"worker_route_counts={counts}")
    for key in sorted(errors):
        if not key.startswith("expert_"):
            print(f"max_error_{key}={errors[key]:.9g}")
    print(f"max_error_experts={max(errors[key] for key in errors if key.startswith('expert_')):.9g}")
    print(f"embedding_read_seconds={embed_seconds:.9f}")
    for key, value in timings.items():
        print(f"stage_{key}_seconds={value:.9f}")
    print(f"transformers_layer_seconds={reference_seconds:.9f}")
    for mode, value in pipeline_times.items():
        print(f"pipeline_{mode}_seconds_including_expert_load_and_ipc={value:.9f}")
    for key in ("reference_seconds", "four_worker_seconds", "sent_bytes", "received_bytes",
                "encode_send_seconds", "collect_seconds", "shutdown_seconds"):
        print(f"worker_{key}={fields[key][0]}")
    print(f"validation=passed rtol={RTOL} atol={ATOL}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=pathlib.Path)
    parser.add_argument("driver", type=pathlib.Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(f"reference=transformers-{transformers.__version__} torch-{torch.__version__} CPU FP32")
    checkpoint = Checkpoint(args.checkpoint)
    tokens = [151644, 872, 198]
    run_case(checkpoint, args.driver, tokens, [0, 1, 2], [True, True, True], "causal")
    run_case(checkpoint, args.driver, tokens, [17, 18, 19], [True, True, False], "masked_offset")


if __name__ == "__main__":
    main()
