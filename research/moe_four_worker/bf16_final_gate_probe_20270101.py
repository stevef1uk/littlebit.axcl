#!/usr/bin/env python3
"""Reference-only, checkpoint-backed BF16 readiness probe; no runtime changes."""

import argparse
import json
import platform

import torch
import torch.nn.functional as F
import transformers

from qwen3_checkpoint_demo import Checkpoint
from qwen3_layer_validation import build_trusted_layer, causal_mask, trusted_embeddings, trusted_tensor
from qwen3_multilayer_validation import trusted_run


def metrics(actual, reference):
    a, b = actual.detach().float(), reference.detach().float()
    if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("invalid comparison")
    delta = (a - b).double()
    return {
        "actual_dtype": str(actual.dtype), "reference_dtype": str(reference.dtype),
        "shape": list(a.shape), "max_abs": float(delta.abs().max()),
        "rms": float(delta.square().mean().sqrt()),
        "different_elements": int((a != b).sum()),
    }


def route(logits):
    probabilities = F.softmax(logits.float(), dim=-1)
    weights, indices = torch.topk(probabilities, 8, dim=-1)
    weights = (weights / weights.sum(dim=-1, keepdim=True)).to(logits.dtype)
    return indices, weights, probabilities


def attention_run(layer, rotary, x, replacement=None):
    captures = {}
    modules = {
        "input_norm": layer.input_layernorm, "q_proj": layer.self_attn.q_proj,
        "k_proj": layer.self_attn.k_proj, "v_proj": layer.self_attn.v_proj,
        "q_norm": layer.self_attn.q_norm, "k_norm": layer.self_attn.k_norm,
        "attention_output": layer.self_attn.o_proj, "post_norm": layer.post_attention_layernorm,
    }
    handles = []
    for name, module in modules.items():
        def hook(_module, _args, output, name=name):
            captures[name] = output.detach().clone()
            if replacement and name in replacement:
                return replacement[name].to(output.dtype)
            return None
        handles.append(module.register_forward_hook(hook))
    try:
        pos = torch.tensor([[17, 18, 19]])
        mask = causal_mask(3, [True, True, True]).to(x.dtype)
        embeddings = rotary(x, pos)
        norm = layer.input_layernorm(x)
        attention, probabilities = layer.self_attn(norm, position_embeddings=embeddings,
                                                    attention_mask=mask)
        residual = x + attention
        if replacement and "residual" in replacement:
            residual = replacement["residual"].to(x.dtype)
        post = layer.post_attention_layernorm(residual)
        logits = layer.mlp.gate(post)
        indices, weights, probs = route(logits)
        captures.update(residual=residual.detach(), probabilities=probabilities.detach(),
                        logits=logits.detach(), indices=indices.detach(),
                        weights=weights.detach(), router_probabilities=probs.detach())
        return captures
    finally:
        for handle in handles:
            handle.remove()


def expert_run(layer, checkpoint, index, x, weight):
    module = layer.mlp.experts[index]
    hidden = checkpoint.config["hidden_size"]
    intermediate = checkpoint.config["moe_intermediate_size"]
    prefix = f"model.layers.2.mlp.experts.{index}"
    for name, shape in (("gate", (intermediate, hidden)), ("up", (intermediate, hidden)),
                        ("down", (hidden, intermediate))):
        getattr(module, f"{name}_proj").weight = torch.nn.Parameter(
            trusted_tensor(checkpoint, f"{prefix}.{name}_proj.weight", shape, x.dtype),
            requires_grad=False,
        )
    stages = {}
    def capture(name):
        def hook(_module, _args, output):
            stages[name] = output.detach().clone()
        return hook
    def product(_module, args):
        stages["product"] = args[0].detach().clone()
    handles = [
        module.gate_proj.register_forward_hook(capture("gate")),
        module.up_proj.register_forward_hook(capture("up")),
        module.act_fn.register_forward_hook(capture("silu")),
        module.down_proj.register_forward_pre_hook(product),
        module.down_proj.register_forward_hook(capture("down")),
    ]
    try:
        result = module(x)
    finally:
        for handle in handles:
            handle.remove()
    if not torch.equal(result, stages["down"]):
        raise ValueError("expert hook mismatch")
    stages["weighted"] = result * weight
    stages["linear_vs_matmul"] = {}
    for name, value in (("gate", x), ("up", x), ("down", stages["product"])):
        projection = getattr(module, f"{name}_proj")
        stages["linear_vs_matmul"][name] = metrics(
            F.linear(value, projection.weight), value @ projection.weight.T
        )
    return stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if transformers.__version__ != "4.55.0" or not torch.__version__.startswith("2.8.0"):
        raise RuntimeError("expected Transformers 4.55.0 and PyTorch 2.8.0")
    checkpoint = Checkpoint(args.checkpoint)
    with torch.inference_mode():
        x = trusted_embeddings(checkpoint, [151644, 872, 198]).unsqueeze(0).to(torch.bfloat16)
        for index in (0, 1):
            x, _, _, _, _ = trusted_run(checkpoint, index, x, [17, 18, 19],
                                         [True, True, True], torch.bfloat16)
        bf_layer, bf_rotary = build_trusted_layer(checkpoint, 2, torch.bfloat16)
        fp_layer, fp_rotary = build_trusted_layer(checkpoint, 2, torch.float32)
        bf = attention_run(bf_layer, bf_rotary, x)
        fp = attention_run(fp_layer, fp_rotary, x.float())
        stages = {}
        for name in ("input_norm", "q_proj", "k_proj", "v_proj", "q_norm", "k_norm",
                     "probabilities", "attention_output", "residual", "post_norm", "logits"):
            stages[name] = metrics(bf[name], fp[name].to(torch.bfloat16))
        interventions = {}
        for name in ("input_norm", "q_proj", "k_proj", "v_proj", "q_norm", "k_norm",
                     "attention_output", "residual", "post_norm"):
            hybrid = attention_run(bf_layer, bf_rotary, x, {name: fp[name]})
            interventions[name] = {
                "topk_token0": hybrid["indices"][0, 0].tolist(),
                "logits_vs_baseline": metrics(hybrid["logits"], bf["logits"]),
            }
        same_post_fp_logits = fp_layer.mlp.gate(bf["post_norm"].float())
        same_post_fp_indices, _, _ = route(same_post_fp_logits)
        rounded_fp_indices, _, _ = route(same_post_fp_logits.to(torch.bfloat16))
        repetitions = []
        for _ in range(5):
            b = attention_run(bf_layer, bf_rotary, x)
            f = attention_run(fp_layer, fp_rotary, x.float())
            repetitions.append({"bf16": b["indices"][0, 0].tolist(),
                                "fp32": f["indices"][0, 0].tolist(),
                                "bf16_logits_16_42": b["logits"][0, 0, [16, 42]].float().tolist(),
                                "fp32_logits_16_42": f["logits"][0, 0, [16, 42]].tolist()})
        b_indices, b_weights = bf["indices"][0, 0], bf["weights"][0, 0]
        expert_results = {}
        bf_aggregate = torch.zeros_like(bf["post_norm"][:, 0, :])
        fp_aggregate = torch.zeros_like(bf_aggregate, dtype=torch.float32)
        for index in sorted(b_indices.tolist()):
            rank = int((b_indices == index).nonzero().item())
            weight = b_weights[rank]
            b = expert_run(bf_layer, checkpoint, index, bf["post_norm"][:, 0, :], weight)
            f = expert_run(fp_layer, checkpoint, index, bf["post_norm"][:, 0, :].float(), weight.float())
            expert_results[str(index)] = {
                name: metrics(b[name], f[name]) for name in
                ("gate", "up", "silu", "product", "down", "weighted")
            }
            expert_results[str(index)]["bf16_linear_vs_matmul"] = b["linear_vs_matmul"]
            expert_results[str(index)]["isolated_same_bf16_input"] = {
                "silu": metrics(b["silu"], F.silu(b["gate"].float())),
                "product": metrics(b["product"], b["silu"].float() * b["up"].float()),
                "down": metrics(
                    b["down"], F.linear(b["product"].float(),
                                         fp_layer.mlp.experts[index].down_proj.weight)
                ),
                "weighted": metrics(b["weighted"], b["down"].float() * weight.float()),
            }
            bf_aggregate.index_add_(0, torch.tensor([0]), b["weighted"])
            fp_aggregate.index_add_(0, torch.tensor([0]), f["weighted"])
        actual_moe, _ = bf_layer.mlp(bf["post_norm"][:, :1, :])
        if not torch.equal(actual_moe[:, 0, :], bf_aggregate):
            raise ValueError("manual BF16 aggregation did not reproduce HF module")
        result = {
            "reference": {"torch": torch.__version__, "transformers": transformers.__version__,
                          "cpu": platform.processor(), "machine": platform.machine(),
                          "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
                          "mkldnn_enabled": torch.backends.mkldnn.enabled, "threads": 1,
                          "checkpoint": str(checkpoint.path), "tokens": [151644, 872, 198],
                          "positions": [17, 18, 19], "layer": 2},
            "same_layer_input_bf16_vs_rounded_fp32": stages,
            "single_stage_interventions": interventions,
            "same_post_norm_router": {
                "bf16_topk": bf["indices"][0, 0].tolist(),
                "fp32_topk": same_post_fp_indices[0, 0].tolist(),
                "fp32_logits_then_bf16_topk": rounded_fp_indices[0, 0].tolist(),
                "bf16_logits_16_42": bf["logits"][0, 0, [16, 42]].float().tolist(),
                "fp32_logits_16_42": same_post_fp_logits[0, 0, [16, 42]].tolist(),
                "fp32_full_path_logits_16_42": fp["logits"][0, 0, [16, 42]].tolist(),
                "logits_bf16_vs_fp32": metrics(bf["logits"], same_post_fp_logits),
            },
            "repetitions": repetitions,
            "experts": expert_results,
            "aggregation": {
                "same_bf16_routes_weights_inputs": metrics(bf_aggregate, fp_aggregate),
                "manual_bf16_matches_hf": True,
                "bf16_route_weights": b_weights.float().tolist(),
                "expert_order": sorted(b_indices.tolist()),
            },
        }
    with open(args.output, "x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
