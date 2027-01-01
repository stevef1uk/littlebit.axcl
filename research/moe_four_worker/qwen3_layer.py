"""Isolated FP32 Qwen3 attention and checkpoint tensor loading."""

import json
import subprocess
import time
from dataclasses import dataclass

import numpy as np

from qwen3_checkpoint_demo import read_bf16


def embedding_rows(checkpoint, token_ids):
    hidden = checkpoint.config["hidden_size"]
    vocabulary = checkpoint.config["vocab_size"]
    path, offset = checkpoint.location("model.embed_tokens.weight", (vocabulary, hidden))
    rows = []
    for token in token_ids:
        if not isinstance(token, (int, np.integer)) or not 0 <= token < vocabulary:
            raise ValueError("invalid token id")
        rows.append(read_bf16((path, offset + int(token) * hidden * 2), (hidden,)))
    if not rows:
        raise ValueError("empty token sequence")
    return np.stack(rows)


def load_layer_weights(checkpoint, layer=0):
    config = checkpoint.config
    hidden = config["hidden_size"]
    head_dim = config["head_dim"]
    query = config["num_attention_heads"] * head_dim
    kv = config["num_key_value_heads"] * head_dim
    prefix = f"model.layers.{layer}"
    shapes = {
        "input_norm": (f"{prefix}.input_layernorm.weight", (hidden,)),
        "post_norm": (f"{prefix}.post_attention_layernorm.weight", (hidden,)),
        "q_proj": (f"{prefix}.self_attn.q_proj.weight", (query, hidden)),
        "k_proj": (f"{prefix}.self_attn.k_proj.weight", (kv, hidden)),
        "v_proj": (f"{prefix}.self_attn.v_proj.weight", (kv, hidden)),
        "o_proj": (f"{prefix}.self_attn.o_proj.weight", (hidden, query)),
        "q_norm": (f"{prefix}.self_attn.q_norm.weight", (head_dim,)),
        "k_norm": (f"{prefix}.self_attn.k_norm.weight", (head_dim,)),
        "router": (f"{prefix}.mlp.gate.weight", (config["num_experts"], hidden)),
    }
    return {
        key: read_bf16(checkpoint.location(name, shape), shape)
        for key, (name, shape) in shapes.items()
    }


def rms_norm(values, weights, epsilon):
    mean_square = np.mean(values * values, axis=-1, keepdims=True, dtype=np.float32)
    return values * (np.float32(1.0) / np.sqrt(mean_square + np.float32(epsilon))) * weights


def rotary(values, positions, theta):
    dim = values.shape[-1]
    if dim % 2:
        raise ValueError("RoPE head dimension must be even")
    exponent = np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)
    inverse = np.float32(1.0) / np.power(np.float32(theta), exponent)
    phase = np.asarray(positions, dtype=np.float32)[:, None] * inverse[None, :]
    cos = np.concatenate((np.cos(phase), np.cos(phase)), axis=-1)[:, None, :]
    sin = np.concatenate((np.sin(phase), np.sin(phase)), axis=-1)[:, None, :]
    half = dim // 2
    rotated = np.concatenate((-values[..., half:], values[..., :half]), axis=-1)
    return values * cos + rotated * sin


@dataclass(frozen=True)
class AttentionCache:
    keys: np.ndarray
    values: np.ndarray
    positions: np.ndarray
    key_valid: np.ndarray


@dataclass(frozen=True)
class ModelCache:
    layers: tuple
    capacity: int
    states: tuple


def attention_forward_cached(embedding, weights, config, positions, key_valid,
                             cache=None, capacity=None):
    count, hidden = embedding.shape
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    head_dim = config["head_dim"]
    positions = np.asarray(positions)
    key_valid = np.asarray(key_valid)
    if (
        count == 0
        or hidden != config["hidden_size"]
        or config["attention_bias"]
        or config["rope_scaling"] is not None
        or config["use_sliding_window"]
        or heads % kv_heads
        or positions.shape != (count,)
        or key_valid.shape != (count,)
        or key_valid.dtype != np.bool_
        or not np.issubdtype(positions.dtype, np.integer)
        or np.any(positions < 0)
        or np.any(positions >= config["max_position_embeddings"])
        or np.any(np.diff(positions) <= 0)
    ):
        raise ValueError("invalid attention dimensions or positions")
    if not isinstance(capacity, int) or isinstance(capacity, bool) or not (
        1 <= capacity <= config["max_position_embeddings"]
    ):
        raise ValueError("invalid cache capacity")
    old_count = 0
    if cache is not None:
        if (not isinstance(cache, AttentionCache)
                or not all(isinstance(value, np.ndarray) for value in
                           (cache.keys, cache.values, cache.positions, cache.key_valid))
                or cache.positions.ndim != 1):
            raise ValueError("invalid attention cache")
        old_count = len(cache.positions)
        if (
            old_count == 0
            or cache.positions.shape != (old_count,)
            or not np.issubdtype(cache.positions.dtype, np.integer)
            or np.any(cache.positions < 0)
            or np.any(cache.positions >= config["max_position_embeddings"])
            or np.any(np.diff(cache.positions) <= 0)
            or positions[0] <= cache.positions[-1]
            or cache.key_valid.shape != (old_count,)
            or cache.key_valid.dtype != np.bool_
            or not cache.key_valid[0]
            or cache.keys.shape != (old_count, kv_heads, head_dim)
            or cache.values.shape != (old_count, kv_heads, head_dim)
            or cache.keys.dtype != np.float32
            or cache.values.dtype != np.float32
            or not np.isfinite(cache.keys).all()
            or not np.isfinite(cache.values).all()
        ):
            raise ValueError("invalid attention cache state or positions")
    if old_count + count > capacity:
        raise ValueError("attention cache capacity exceeded")
    all_valid = np.concatenate((cache.key_valid, key_valid)) if cache is not None else key_valid.copy()
    allowed = (np.arange(old_count + count)[None, :]
               <= old_count + np.arange(count)[:, None]) & all_valid[None, :]
    if not np.all(np.any(allowed, axis=1)):
        raise ValueError("attention query has no valid causal key")
    stages = {"embedding": embedding}
    timings = {}
    start = time.perf_counter()
    normalized = rms_norm(embedding, weights["input_norm"], config["rms_norm_eps"])
    stages["input_norm"] = normalized
    timings["input_norm"] = time.perf_counter() - start

    start = time.perf_counter()
    q = normalized @ weights["q_proj"].T
    k = normalized @ weights["k_proj"].T
    v = normalized @ weights["v_proj"].T
    stages.update(q_proj=q, k_proj=k, v_proj=v)
    q = rms_norm(q.reshape(count, heads, head_dim), weights["q_norm"], config["rms_norm_eps"])
    k = rms_norm(k.reshape(count, kv_heads, head_dim), weights["k_norm"], config["rms_norm_eps"])
    v = v.reshape(count, kv_heads, head_dim)
    stages.update(q_norm=q, k_norm=k)
    timings["qkv_and_norm"] = time.perf_counter() - start

    start = time.perf_counter()
    q = rotary(q, positions, config["rope_theta"])
    k = rotary(k, positions, config["rope_theta"])
    stages.update(q_rope=q, k_rope=k)
    timings["rope"] = time.perf_counter() - start

    start = time.perf_counter()
    all_k = np.concatenate((cache.keys, k)) if cache is not None else k.copy()
    all_v = np.concatenate((cache.values, v)) if cache is not None else v.copy()
    all_positions = np.concatenate((cache.positions, positions)) if cache is not None else positions.copy()
    for array in (all_k, all_v, all_positions, all_valid):
        array.setflags(write=False)
    next_cache = AttentionCache(all_k, all_v, all_positions, all_valid)
    timings["cache_update"] = time.perf_counter() - start

    start = time.perf_counter()
    groups = np.arange(heads) // (heads // kv_heads)
    keys = all_k[:, groups, :]
    values = all_v[:, groups, :]
    scores = np.einsum("thd,shd->hts", q, keys) * np.float32(head_dim**-0.5)
    scores = np.where(allowed[None, :, :], scores, -np.inf)
    scores -= np.max(scores, axis=-1, keepdims=True)
    probabilities = np.exp(scores)
    probabilities /= np.sum(probabilities, axis=-1, keepdims=True)
    context = np.einsum("hts,shd->thd", probabilities, values).reshape(count, -1)
    stages["attention_probabilities"] = probabilities
    stages["attention_context"] = context
    attention = context @ weights["o_proj"].T
    stages["attention_output"] = attention
    residual = embedding + attention
    stages["attention_residual"] = residual
    timings["attention_and_output"] = time.perf_counter() - start

    start = time.perf_counter()
    post_norm = rms_norm(residual, weights["post_norm"], config["rms_norm_eps"])
    logits = post_norm @ weights["router"].T
    stages.update(post_norm=post_norm, router_logits=logits)
    timings["post_norm_and_router"] = time.perf_counter() - start
    return stages, timings, next_cache


def attention_forward(embedding, weights, config, positions, key_valid):
    stages, timings, _ = attention_forward_cached(
        embedding, weights, config, positions, key_valid,
        capacity=config["max_position_embeddings"],
    )
    return stages, timings


def selected_experts(logits, top_k):
    if logits.ndim != 2 or not 1 <= top_k <= logits.shape[1] or not np.isfinite(logits).all():
        raise ValueError("invalid router logits or top-k")
    return [
        sorted(range(logits.shape[1]), key=lambda index: (-float(row[index]), index))[:top_k]
        for row in logits
    ]


def worker_run(driver, checkpoint, stages, selected, mode="both", details=True, layer=0,
               test_fault=None):
    serialize_begin = time.perf_counter()
    config = checkpoint.config
    count = stages["post_norm"].shape[0]
    experts = config["num_experts"]
    hidden = config["hidden_size"]
    intermediate = config["moe_intermediate_size"]
    top_k = config["num_experts_per_tok"]
    used = sorted({expert for row in selected for expert in row})
    owners = [expert % 4 for expert in range(experts)]
    lines = [f"{hidden} {intermediate} {experts} {top_k} {len(used)}"]
    lines.append(" ".join(format(float(value), ".9g") for value in stages["post_norm"].flat))
    lines.append(" ".join(format(float(value), ".9g") for value in stages["router_logits"].flat))
    lines.append(" ".join(str(owner) for owner in owners))
    for expert in used:
        lines.append(str(expert))
        prefix = f"model.layers.{layer}.mlp.experts.{expert}"
        for projection, shape in (
            ("gate", (intermediate, hidden)),
            ("up", (intermediate, hidden)),
            ("down", (hidden, intermediate)),
        ):
            path, offset = checkpoint.location(f"{prefix}.{projection}_proj.weight", shape)
            lines.append(f"{json.dumps(str(path), ensure_ascii=False)} {offset}")
    command = [str(driver.resolve(strict=True)), "--tokens", str(count), "--mode", mode]
    if details:
        command.append("--details")
    if test_fault is not None:
        if test_fault != "exit" or mode == "reference":
            raise ValueError("invalid test fault")
        command.append("--test-exit-worker")
    serialization_seconds = time.perf_counter() - serialize_begin
    process_begin = time.perf_counter()
    process = subprocess.run(
        command, input="\n".join(lines) + "\n", text=True, capture_output=True, check=False
    )
    subprocess_seconds = time.perf_counter() - process_begin
    if process.returncode:
        raise RuntimeError(f"checkpoint driver failed ({process.returncode}): {process.stderr}")
    parse_begin = time.perf_counter()
    fields = {}
    routes = {}
    for line in process.stdout.splitlines():
        key, *values = line.split()
        if key == "route":
            token, expert = map(int, values[:2])
            if (token, expert) in routes:
                raise ValueError("duplicate expert result")
            routes[token, expert] = np.asarray(values[2:], dtype=np.float32)
        else:
            if key in fields:
                raise ValueError(f"duplicate driver field: {key}")
            fields[key] = values
    expected_routes = {(token, expert) for token, row in enumerate(selected) for expert in row}
    if details and set(routes) != expected_routes:
        raise ValueError("worker route identities differ from selected experts")
    result = np.asarray(fields["output"], dtype=np.float32).reshape(count, hidden)
    if not np.isfinite(result).all():
        raise ValueError("non-finite expert output")
    counts = [sum(owners[expert] == rank for row in selected for expert in row) for rank in range(4)]
    measurements = {
        "python_serialize_seconds": serialization_seconds,
        "python_subprocess_seconds": subprocess_seconds,
        "python_parse_seconds": time.perf_counter() - parse_begin,
    }
    for key, value in measurements.items():
        if key in fields:
            raise ValueError(f"duplicate driver field: {key}")
        fields[key] = [str(value)]
    return result, routes, fields, counts


def execute_layer(checkpoint, driver, token_ids, positions, key_valid, weights,
                  mode="worker", details=False):
    begin = time.perf_counter()
    embedding_begin = time.perf_counter()
    embedding = embedding_rows(checkpoint, token_ids)
    embedding_seconds = time.perf_counter() - embedding_begin
    stages, timings = attention_forward(embedding, weights, checkpoint.config, positions, key_valid)
    selected = selected_experts(stages["router_logits"], checkpoint.config["num_experts_per_tok"])
    result, routes, fields, counts = worker_run(
        driver, checkpoint, stages, selected, mode=mode, details=details
    )
    output = stages["attention_residual"] + result
    timings["embedding_read"] = embedding_seconds
    timings["pipeline_including_expert_load_and_ipc"] = time.perf_counter() - begin
    return output, stages, selected, routes, fields, counts, timings


def execute_layers(checkpoint, driver, token_ids, positions, key_valid, layers, weights,
                   capacity, cache=None, mode="worker", runtime=None):
    """Execute consecutive layers for a batch, returning new cache only on success."""
    tokens = np.asarray(token_ids)
    positions = np.asarray(positions)
    valid = np.asarray(key_valid)
    layer_ids = tuple(layers)
    if runtime is not None and mode != "worker":
        raise ValueError("persistent runtime requires worker mode")
    if (
        tokens.ndim != 2 or not tokens.size or positions.shape != tokens.shape
        or valid.shape != tokens.shape or valid.dtype != np.bool_
        or not np.issubdtype(tokens.dtype, np.integer)
        or not layer_ids or len(weights) != len(layer_ids)
        or any(not isinstance(layer, int) or isinstance(layer, bool)
               or not 0 <= layer < checkpoint.config["num_hidden_layers"] for layer in layer_ids)
        or any(b != a + 1 for a, b in zip(layer_ids, layer_ids[1:]))
    ):
        raise ValueError("invalid batch, layer sequence or weights")
    batch = tokens.shape[0]
    if cache is None:
        old_states = tuple(tuple(None for _ in range(batch)) for _ in layer_ids)
    else:
        if (
            not isinstance(cache, ModelCache) or cache.layers != layer_ids
            or cache.capacity != capacity or not isinstance(cache.states, tuple)
            or len(cache.states) != len(layer_ids)
            or any(not isinstance(states, tuple) or len(states) != batch for states in cache.states)
            or any(not isinstance(state, AttentionCache) for states in cache.states for state in states)
        ):
            raise ValueError("invalid model cache")
        old_states = cache.states
        for states in old_states[1:]:
            for first, current in zip(old_states[0], states):
                if (not np.array_equal(first.positions, current.positions)
                        or not np.array_equal(first.key_valid, current.key_valid)):
                    raise ValueError("inconsistent model cache positions or mask")
    hidden = np.stack([embedding_rows(checkpoint, row) for row in tokens])
    next_states = []
    records = []
    for index, (layer, layer_weights) in enumerate(zip(layer_ids, weights)):
        outputs, states, layer_records = [], [], []
        for item in range(batch):
            stages, timings, state = attention_forward_cached(
                hidden[item], layer_weights, checkpoint.config, positions[item], valid[item],
                old_states[index][item], capacity,
            )
            route_begin = time.perf_counter()
            selected = selected_experts(stages["router_logits"], checkpoint.config["num_experts_per_tok"])
            timings["route_selection"] = time.perf_counter() - route_begin
            worker_begin = time.perf_counter()
            if runtime is None:
                result, _, fields, counts = worker_run(
                    driver, checkpoint, stages, selected, mode=mode, details=False, layer=layer,
                )
            else:
                result, _, fields, counts = runtime.run(
                    checkpoint, stages, selected, layer, details=False,
                )
            timings["moe_total"] = time.perf_counter() - worker_begin
            output = stages["attention_residual"] + result
            outputs.append(output)
            states.append(state)
            layer_records.append((stages, selected, fields, counts, timings, output))
        hidden = np.stack(outputs)
        next_states.append(tuple(states))
        records.append(layer_records)
    return hidden, records, ModelCache(layer_ids, capacity, tuple(next_states))
