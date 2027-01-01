#!/usr/bin/env python3
"""Validate consecutive checkpoint layers and cache against Transformers."""

import argparse
import pathlib
import time
from unittest import mock

import numpy as np
import torch
import transformers
from transformers.cache_utils import DynamicCache

from qwen3_checkpoint_demo import Checkpoint
from qwen3_layer import embedding_rows, execute_layers, load_layer_weights, worker_run
from qwen3_layer_validation import (
    ATOL, RTOL, attach_hooks, build_trusted_layer, causal_mask, compare, set_parameter,
    trusted_tensor,
)


def trusted_run(checkpoint, index, input_tensor, positions, valid, dtype, expected_selected=None):
    config = checkpoint.config
    layer, rotary = build_trusted_layer(checkpoint, index, dtype)
    position_tensor = torch.tensor([positions], dtype=torch.long)
    mask = causal_mask(len(positions), valid).to(dtype)
    with torch.inference_mode():
        position_embeddings = rotary(input_tensor, position_tensor)
        norm = layer.input_layernorm(input_tensor)
        attention, _ = layer.self_attn(norm, position_embeddings=position_embeddings, attention_mask=mask)
        logits = layer.mlp.gate(layer.post_attention_layernorm(input_tensor + attention))
        chosen = torch.topk(torch.softmax(logits.float(), dim=-1),
                            config["num_experts_per_tok"], dim=-1).indices
        selected = chosen.reshape(len(positions), -1).tolist()
        if expected_selected is not None:
            for token, (actual, expected) in enumerate(zip(selected, expected_selected)):
                if set(actual) != set(expected):
                    raise ValueError(f"layer {index} token {token}: expert selections differ")
        for expert in sorted({expert for row in selected for expert in row}):
            module = layer.mlp.experts[expert]
            prefix = f"model.layers.{index}.mlp.experts.{expert}"
            for projection, shape in (
                ("gate", (config["moe_intermediate_size"], config["hidden_size"])),
                ("up", (config["moe_intermediate_size"], config["hidden_size"])),
                ("down", (config["hidden_size"], config["moe_intermediate_size"])),
            ):
                set_parameter(getattr(module, f"{projection}_proj"),
                              trusted_tensor(checkpoint, f"{prefix}.{projection}_proj.weight",
                                             shape, dtype))
        captures = {}
        handles = attach_hooks(layer, captures)
        try:
            begin = time.perf_counter()
            output = layer(input_tensor, position_embeddings=position_embeddings, attention_mask=mask)
            elapsed = time.perf_counter() - begin
        finally:
            for handle in handles:
                handle.remove()

        # Feed the same full-prefix inputs through the independent HF dynamic cache.
        cache = DynamicCache()
        cached_outputs = []
        for token in range(len(positions)):
            part = input_tensor[:, token:token + 1]
            part_positions = position_tensor[:, token:token + 1]
            pos = rotary(part, part_positions)
            part_mask = mask[:, :, token:token + 1, :token + 1]
            cached_outputs.append(layer(part, position_embeddings=pos, attention_mask=part_mask,
                                        past_key_value=cache))
        hf_cached = torch.cat(cached_outputs, dim=1)
    return output, captures, selected, elapsed, hf_cached


def run(checkpoint, driver, count, masked, failure_check, batch_check):
    tokens = np.asarray([[151644, 872, 198]], dtype=np.int64)
    positions = np.asarray([[17, 18, 19]], dtype=np.int64)
    valid = np.asarray([[True, not masked, True]])
    layers = tuple(range(count))
    start = time.perf_counter()
    weights = [load_layer_weights(checkpoint, i) for i in layers]
    print(f"attention_weights_load_seconds={time.perf_counter() - start:.9f}")
    start = time.perf_counter()
    full, records, _ = execute_layers(
        checkpoint, driver, tokens, positions, valid, layers, weights, 3, mode="worker"
    )
    print(f"pipeline_worker_seconds={time.perf_counter() - start:.9f}")
    start = time.perf_counter()
    sequential, sequential_records, _ = execute_layers(
        checkpoint, driver, tokens, positions, valid, layers, weights, 3, mode="reference"
    )
    print(f"pipeline_sequential_seconds={time.perf_counter() - start:.9f}")
    compare("sequential_worker", sequential, full, {})
    start = time.perf_counter()
    warm, warm_records, _ = execute_layers(
        checkpoint, driver, tokens, positions, valid, layers, weights, 3, mode="worker"
    )
    print(f"pipeline_repeat_worker_seconds={time.perf_counter() - start:.9f}")
    compare("repeated_worker", warm, full, {})

    for chunks in ((1, 1, 1), (2, 1)):
        cache = None
        decoded = []
        layer_outputs = [[] for _ in layers]
        token = 0
        for size in chunks:
            end = token + size
            value, chunk_records, cache = execute_layers(
                checkpoint, driver, tokens[:, token:end], positions[:, token:end],
                valid[:, token:end], layers, weights, 3, cache, mode="worker",
            )
            for index in layers:
                for actual, expected in zip(chunk_records[index][0][1],
                                            records[index][0][1][token:end]):
                    if set(actual) != set(expected):
                        raise ValueError(f"layer {index}: cached expert selection differs")
                layer_outputs[index].append(chunk_records[index][0][5])
            decoded.append(value)
            token = end
        errors = {}
        compare("multi_layer_cached_decode", np.concatenate(decoded, axis=1), full, errors)
        layer_errors = []
        for index in layers:
            layer_error = {}
            compare("cached_layer", np.concatenate(layer_outputs[index]), records[index][0][5],
                    layer_error)
            layer_errors.append(layer_error["cached_layer"])
        print(f"cache_chunks={chunks} cached_vs_full_max_error="
              f"{errors['multi_layer_cached_decode']:.9g} "
              f"layer_errors={layer_errors} expert_selections_match=True")

    if failure_check:
        _, _, original = execute_layers(
            checkpoint, driver, tokens[:, :1], positions[:, :1], valid[:, :1],
            layers, weights, 3,
        )

        def inject(*args, **kwargs):
            if kwargs["layer"] == 1:
                kwargs["test_fault"] = "exit"
            return worker_run(*args, **kwargs)

        with mock.patch("qwen3_layer.worker_run", side_effect=inject):
            try:
                execute_layers(checkpoint, driver, tokens[:, 1:2], positions[:, 1:2],
                               valid[:, 1:2], layers, weights, 3, original)
            except RuntimeError as error:
                if "checkpoint driver failed" not in str(error):
                    raise
            else:
                raise ValueError("injected worker failure unexpectedly succeeded")
        if any(state.positions.tolist() != [17] for states in original.states for state in states):
            raise ValueError("cache changed after failed execution")
        recovered, _, _ = execute_layers(
            checkpoint, driver, tokens[:, 1:2], positions[:, 1:2], valid[:, 1:2],
            layers, weights, 3, original,
        )
        compare("failure_recovery", recovered, full[:, 1:2], {})
        print("worker_failure_and_retry=passed")

    if batch_check:
        batch_tokens = np.asarray([[151644, 872], [198, 872]], dtype=np.int64)
        batch_positions = np.asarray([[0, 1], [23, 24]], dtype=np.int64)
        batch_valid = np.asarray([[True, True], [True, False]])
        batched, batch_records, _ = execute_layers(
            checkpoint, driver, batch_tokens, batch_positions, batch_valid, layers, weights, 2
        )
        batch_cache = None
        batch_decoded = []
        batch_layer_outputs = [[[] for _ in range(2)] for _ in layers]
        for token in range(2):
            part, part_records, batch_cache = execute_layers(
                checkpoint, driver, batch_tokens[:, token:token + 1],
                batch_positions[:, token:token + 1], batch_valid[:, token:token + 1],
                layers, weights, 2, batch_cache,
            )
            for index in layers:
                for item in range(2):
                    if set(part_records[index][item][1][0]) != set(batch_records[index][item][1][token]):
                        raise ValueError(f"batch {item} layer {index}: cached selection differs")
                    batch_layer_outputs[index][item].append(part_records[index][item][5])
            batch_decoded.append(part)
        batch_errors = {}
        compare("batch_cache", np.concatenate(batch_decoded, axis=1), batched, batch_errors)
        for item in range(2):
            reference_item = torch.from_numpy(embedding_rows(checkpoint, batch_tokens[item])).unsqueeze(0)
            for index in layers:
                compare(f"batch_{item}_layer_{index}_cache",
                        np.concatenate(batch_layer_outputs[index][item]),
                        batch_records[index][item][5], batch_errors)
                reference_item, _, _, _, _ = trusted_run(
                    checkpoint, index, reference_item, batch_positions[item].tolist(),
                    batch_valid[item].tolist(), torch.float32, batch_records[index][item][1],
                )
                compare(f"batch_{item}_layer_{index}", batch_records[index][item][5],
                        reference_item[0].numpy(), batch_errors)
                print(f"batch={item} layer={index} hf_max_error="
                      f"{batch_errors[f'batch_{item}_layer_{index}']:.9g} "
                      f"cache_max_error={batch_errors[f'batch_{item}_layer_{index}_cache']:.9g} "
                      f"output_max_abs={np.max(np.abs(reference_item.numpy())):.9g}")
        print(f"batch_size=2 batch_cached_max_error={batch_errors['batch_cache']:.9g} "
              f"expert_selections_match=True")

    reference = torch.from_numpy(embedding_rows(checkpoint, tokens[0])).unsqueeze(0)
    bf16_reference = reference.to(torch.bfloat16)
    reference_total = 0.0
    for index in layers:
        stages, selected, fields, counts, timings, output = records[index][0]
        result, captures, chosen, elapsed, hf_cached = trusted_run(
            checkpoint, index, reference, positions[0].tolist(), valid[0].tolist(),
            torch.float32, selected,
        )
        reference_total += elapsed
        errors = {}
        for name in ("input_norm", "q_proj", "k_proj", "v_proj", "q_norm", "k_norm",
                     "attention_context", "attention_output", "attention_residual", "post_norm"):
            compare(name, stages[name], captures[name][0].numpy(), errors)
        compare("attention_probabilities", stages["attention_probabilities"],
                captures["attention_probabilities"][0].numpy(), errors)
        compare("router_logits", stages["router_logits"],
                captures["router_logits"].numpy().reshape(3, -1), errors)
        compare("layer_output", output, result[0].numpy(), errors)
        compare("hf_dynamic_cache", hf_cached.numpy(), result.numpy(), errors)
        print(f"layer={index} max_output_error={errors['layer_output']:.9g} "
              f"max_intermediate_error={max(errors.values()):.9g} "
              f"output_max_abs={np.max(np.abs(result.numpy())):.9g} "
              f"hf_cached_error={errors['hf_dynamic_cache']:.9g} worker_counts={counts}")
        print(f"layer={index} stage_seconds={timings} "
              f"moe_reference_seconds={fields['reference_seconds'][0]} "
              f"moe_worker_seconds={fields['four_worker_seconds'][0]} "
              f"expert_load_seconds={fields['weight_load_seconds'][0]} "
              f"plan_and_validation_seconds={fields['plan_seconds'][0]} "
              f"aggregation_seconds={fields['aggregation_seconds'][0]} "
              f"python_serialize_seconds={fields['python_serialize_seconds'][0]} "
              f"python_subprocess_seconds={fields['python_subprocess_seconds'][0]} "
              f"encode_send_seconds={fields['encode_send_seconds'][0]} "
              f"collect_including_compute_seconds={fields['collect_seconds'][0]} "
              f"sent_bytes={fields['sent_bytes'][0]} received_bytes={fields['received_bytes'][0]}")
        sequential_fields = sequential_records[index][0][2]
        repeat_fields = warm_records[index][0][2]
        print(f"layer={index} sequential_expert_load_seconds="
              f"{sequential_fields['weight_load_seconds'][0]} "
              f"sequential_moe_seconds={sequential_fields['reference_seconds'][0]} "
              f"repeated_expert_load_seconds={repeat_fields['weight_load_seconds'][0]} "
              f"repeated_moe_seconds={repeat_fields['four_worker_seconds'][0]}")

        bf16_result, bf16_captures, bf16_chosen, bf16_elapsed, bf16_cached = trusted_run(
            checkpoint, index, bf16_reference, positions[0].tolist(), valid[0].tolist(),
            torch.bfloat16,
        )
        bf16_output_error = np.max(np.abs(bf16_result.float().numpy() - result.numpy()))
        bf16_attention_error = np.max(np.abs(
            bf16_captures["attention_output"].float().numpy()
            - captures["attention_output"].numpy()
        ))
        bf16_cache_error = np.max(np.abs(bf16_cached.float().numpy() - bf16_result.float().numpy()))
        changed = sum(set(a) != set(b) for a, b in zip(chosen, bf16_chosen))
        print(f"layer={index} hf_bf16_vs_fp32_output_max_error={bf16_output_error:.9g} "
              f"attention_max_error={bf16_attention_error:.9g} "
              f"cached_vs_full_max_error={bf16_cache_error:.9g} "
              f"tokens_with_routing_changes={changed} hf_bf16_seconds={bf16_elapsed:.9f}")
        if changed:
            print(f"layer={index} fp32_experts={chosen} bf16_experts={bf16_chosen}")
            same_input, _, same_chosen, _, _ = trusted_run(
                checkpoint, index, bf16_reference.float(), positions[0].tolist(),
                valid[0].tolist(), torch.float32,
            )
            same_input_error = np.max(np.abs(
                bf16_result.float().numpy() - same_input.numpy()
            ))
            same_input_changes = sum(
                set(a) != set(b) for a, b in zip(same_chosen, bf16_chosen)
            )
            print(f"layer={index} same_input_bf16_vs_fp32_output_max_error="
                  f"{same_input_error:.9g} tokens_with_routing_changes={same_input_changes}")
        reference = result
        bf16_reference = bf16_result
    print(f"hf_resident_layer_seconds_total={reference_total:.9f}")
    print(f"validation=passed layers={count} rtol={RTOL} atol={ATOL}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=pathlib.Path)
    parser.add_argument("driver", type=pathlib.Path)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--masked", action="store_true")
    parser.add_argument("--failure-check", action="store_true")
    parser.add_argument("--batch-check", action="store_true")
    args = parser.parse_args()
    if not 2 <= args.layers <= 4:
        parser.error("select 2 to 4 consecutive layers")
    torch.set_num_threads(1)
    print(f"reference=transformers-{transformers.__version__} torch-{torch.__version__} CPU")
    ones = torch.ones((1, 512), dtype=torch.bfloat16)
    matrix_sum = (ones @ ones.T).item()
    rounded_sum = torch.zeros((), dtype=torch.bfloat16)
    for _ in range(512):
        rounded_sum += torch.ones((), dtype=torch.bfloat16)
    print(f"bf16_accumulation_probe_matmul={matrix_sum:g} "
          f"bf16_round_each_add={rounded_sum.item():g} fp32_exact_sum=512")
    print(f"masked_middle_key={args.masked}")
    run(Checkpoint(args.checkpoint), args.driver, args.layers, args.masked,
        args.failure_check, args.batch_check)


if __name__ == "__main__":
    main()
