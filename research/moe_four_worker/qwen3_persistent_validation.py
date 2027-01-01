#!/usr/bin/env python3
"""Validate and measure persistent checkpoint-backed MoE workers."""

import argparse
import pathlib
import time

import numpy as np
import torch

from persistent_checkpoint import CheckpointFingerprint
from persistent_runtime import PersistentRuntime
from qwen3_checkpoint_demo import Checkpoint
from qwen3_layer import embedding_rows, execute_layers, load_layer_weights
from qwen3_layer_validation import compare
from qwen3_multilayer_validation import trusted_run


def verify_reference(checkpoint, tokens, positions, valid, records):
    errors = []
    for item in range(len(tokens)):
        reference = torch.from_numpy(embedding_rows(checkpoint, tokens[item])).unsqueeze(0)
        for layer in range(len(records)):
            stages, selected, _, _, _, output = records[layer][item]
            reference, captures, _, _, _ = trusted_run(
                checkpoint, layer, reference, positions[item].tolist(), valid[item].tolist(),
                torch.float32, selected,
            )
            stage_errors = {}
            for name in ("input_norm", "q_proj", "k_proj", "v_proj", "q_norm", "k_norm",
                         "attention_context", "attention_output", "attention_residual", "post_norm"):
                compare(name, stages[name], captures[name][0].numpy(), stage_errors)
            compare("attention_probabilities", stages["attention_probabilities"],
                    captures["attention_probabilities"][0].numpy(), stage_errors)
            compare("router_logits", stages["router_logits"],
                    captures["router_logits"].numpy().reshape(len(tokens[item]), -1), stage_errors)
            compare("layer_output", output, reference[0].numpy(), stage_errors)
            errors.append((item, layer, stage_errors["layer_output"], max(stage_errors.values())))
    return errors


def summarize(label, seconds, records):
    print(f"{label}_pipeline_seconds={seconds:.9f}")
    for layer, batch in enumerate(records):
        for item, (_, _, fields, counts, timings, _) in enumerate(batch):
            print(f"{label}_layer={layer} batch={item} stage_seconds={timings} "
                  f"worker_counts={counts} cache_hits={fields['cache_hits'][0]} "
                  f"cache_misses={fields['cache_misses'][0]} "
                  f"worker_load_seconds_sum={fields['weight_load_seconds'][0]} "
                  f"worker_compute_seconds_sum={fields['expert_compute_seconds'][0]} "
                  f"send_seconds={fields['encode_send_seconds'][0]} "
                  f"resident_experts={fields['resident_experts']} "
                  f"collection_including_compute_seconds={fields['collect_seconds'][0]}")


def worker_pss(runtime):
    total = 0
    for process in runtime.processes.values():
        with pathlib.Path(f"/proc/{process.pid}/smaps_rollup").open(encoding="ascii") as stream:
            for line in stream:
                if line.startswith("Pss:"):
                    total += int(line.split()[1])
                    break
            else:
                raise ValueError(f"missing PSS for worker {process.pid}")
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=pathlib.Path)
    parser.add_argument("driver", type=pathlib.Path)
    parser.add_argument("library", type=pathlib.Path)
    parser.add_argument("--capacities", type=int, nargs="+", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoint = Checkpoint(args.checkpoint)
    tokens = np.asarray([[151644, 872, 198]], dtype=np.int64)
    positions = np.asarray([[17, 18, 19]], dtype=np.int64)
    valid = np.asarray([[True, True, True]])
    layers = (0, 1, 2)
    begin = time.perf_counter()
    weights = [load_layer_weights(checkpoint, layer) for layer in layers]
    print(f"attention_preload_seconds={time.perf_counter() - begin:.9f}", flush=True)
    begin = time.perf_counter()
    baseline, _, _ = execute_layers(
        checkpoint, args.driver, tokens, positions, valid, layers, weights, 3, mode="reference"
    )
    print(f"fresh_sequential_seconds={time.perf_counter() - begin:.9f}", flush=True)
    begin = time.perf_counter()
    fresh, _, _ = execute_layers(
        checkpoint, args.driver, tokens, positions, valid, layers, weights, 3, mode="worker"
    )
    print(f"fresh_worker_seconds={time.perf_counter() - begin:.9f}", flush=True)
    compare("fresh_reference", fresh, baseline, {})
    fingerprint = CheckpointFingerprint(checkpoint)
    print(f"checkpoint_fingerprint={fingerprint.digest} "
          f"checkpoint_fingerprint_seconds={fingerprint.seconds:.9f}", flush=True)

    for capacity in args.capacities:
        print(f"capacity_per_worker={capacity}", flush=True)
        runtime = PersistentRuntime(checkpoint, fingerprint, args.library, capacity)
        print(f"worker_startup_seconds={runtime.startup_seconds:.9f} "
              f"worker_pids={[runtime.processes[i].pid for i in range(4)]}", flush=True)
        try:
            begin = time.perf_counter()
            cold, records, _ = execute_layers(
                checkpoint, args.driver, tokens, positions, valid, layers, weights, 3, runtime=runtime
            )
            summarize("cold", time.perf_counter() - begin, records)
            compare("cold_vs_baseline", cold, baseline, {})
            cold_pss = worker_pss(runtime)
            begin = time.perf_counter()
            warm, warm_records, _ = execute_layers(
                checkpoint, args.driver, tokens, positions, valid, layers, weights, 3, runtime=runtime
            )
            summarize("warm", time.perf_counter() - begin, warm_records)
            compare("warm_vs_baseline", warm, baseline, {})
            original_pids = [runtime.processes[i].pid for i in range(4)]
            for _ in range(5):
                repeated, _, _ = execute_layers(
                    checkpoint, args.driver, tokens, positions, valid, layers, weights, 3,
                    runtime=runtime,
                )
                compare("repeated", repeated, baseline, {})
            if [runtime.processes[i].pid for i in range(4)] != original_pids:
                raise ValueError("worker processes were recreated")
            print(f"worker_pss_after_cold_kib={cold_pss} "
                  f"worker_pss_after_five_repeats_kib={worker_pss(runtime)} "
                  f"worker_pids_unchanged=True", flush=True)
            print(f"causal_reference_errors={verify_reference(checkpoint, tokens, positions, valid, records)}",
                  flush=True)

            for chunks in (((0, 1), (1, 2), (2, 3)), ((0, 2), (2, 3))):
                cache = None
                pieces = []
                for start, stop in chunks:
                    part, part_records, cache = execute_layers(
                        checkpoint, args.driver, tokens[:, start:stop], positions[:, start:stop],
                        valid[:, start:stop], layers, weights, 3, cache, runtime=runtime
                    )
                    for layer in layers:
                        for actual, expected in zip(part_records[layer][0][1],
                                                    records[layer][0][1][start:stop]):
                            if set(actual) != set(expected):
                                raise ValueError("cached expert selections differ")
                    pieces.append(part)
                cache_errors = {}
                compare("decode", np.concatenate(pieces, axis=1), cold, cache_errors)
                print(f"cached_chunks={chunks} max_error={cache_errors['decode']:.9g} "
                      "expert_selections_match=True", flush=True)

            batch_tokens = np.asarray([[151644, 872], [198, 872]], dtype=np.int64)
            batch_positions = np.asarray([[0, 1], [23, 24]], dtype=np.int64)
            batch_valid = np.asarray([[True, True], [True, False]])
            batch_output, batch_records, _ = execute_layers(
                checkpoint, args.driver, batch_tokens, batch_positions, batch_valid,
                layers, weights, 2, runtime=runtime,
            )
            print(f"batch_reference_errors={verify_reference(checkpoint, batch_tokens, batch_positions, batch_valid, batch_records)}",
                  flush=True)
            batch_cache = None
            batch_pieces = []
            for index in range(2):
                part, part_records, batch_cache = execute_layers(
                    checkpoint, args.driver, batch_tokens[:, index:index + 1],
                    batch_positions[:, index:index + 1], batch_valid[:, index:index + 1],
                    layers, weights, 2, batch_cache, runtime=runtime,
                )
                for layer in layers:
                    for item in range(2):
                        if set(part_records[layer][item][1][0]) != set(batch_records[layer][item][1][index]):
                            raise ValueError("batched cached expert selections differ")
                batch_pieces.append(part)
            batch_errors = {}
            compare("batch_decode", np.concatenate(batch_pieces, axis=1), batch_output, batch_errors)
            print(f"batch_decode_max_error={batch_errors['batch_decode']:.9g}", flush=True)

        finally:
            begin = time.perf_counter()
            runtime.close()
            print(f"worker_shutdown_seconds={time.perf_counter() - begin:.9f}", flush=True)
        with PersistentRuntime(checkpoint, fingerprint, args.library, capacity) as failure_pool:
            stage, selected = records[1][0][0:2]
            try:
                failure_pool.run(checkpoint, stage, selected, 1, test_exit=selected[0][0] % 4)
            except (RuntimeError, OSError):
                pass
            else:
                raise ValueError("worker fault did not fail the request")
            try:
                failure_pool.run(checkpoint, stage, selected, 1)
            except RuntimeError:
                pass
            else:
                raise ValueError("failed pool was reused")
            print("worker_failure_invalidated_pool=True", flush=True)
        with PersistentRuntime(checkpoint, fingerprint, args.library, capacity) as recovered:
            retried, _, _ = execute_layers(
                checkpoint, args.driver, tokens, positions, valid, layers, weights, 3, runtime=recovered
            )
            compare("recovered", retried, baseline, {})
            print("new_pool_recovery=passed", flush=True)
    print("persistent_validation=passed", flush=True)


if __name__ == "__main__":
    main()
