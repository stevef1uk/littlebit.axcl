"""Isolated FP32 Qwen3 attention and checkpoint tensor loading."""

import json
import subprocess
import time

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


def attention_forward(embedding, weights, config, positions, key_valid):
    count, hidden = embedding.shape
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    head_dim = config["head_dim"]
    positions = np.asarray(positions)
    key_valid = np.asarray(key_valid, dtype=bool)
    if (
        hidden != config["hidden_size"]
        or config["attention_bias"]
        or config["rope_scaling"] is not None
        or config["use_sliding_window"]
        or heads % kv_heads
        or len(positions) != count
        or len(key_valid) != count
        or not np.issubdtype(positions.dtype, np.integer)
        or np.any(positions < 0)
        or np.any(positions >= config["max_position_embeddings"])
        or np.any(np.diff(positions) <= 0)
    ):
        raise ValueError("invalid attention dimensions or positions")
    allowed = np.tri(count, count, dtype=bool) & key_valid[None, :]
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
    groups = np.arange(heads) // (heads // kv_heads)
    keys = k[:, groups, :]
    values = v[:, groups, :]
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
    return stages, timings


def selected_experts(logits, top_k):
    if logits.ndim != 2 or not 1 <= top_k <= logits.shape[1] or not np.isfinite(logits).all():
        raise ValueError("invalid router logits or top-k")
    return [
        sorted(range(logits.shape[1]), key=lambda index: (-float(row[index]), index))[:top_k]
        for row in logits
    ]


def worker_run(driver, checkpoint, stages, selected, mode="both", details=True):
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
        prefix = f"model.layers.0.mlp.experts.{expert}"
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
    process = subprocess.run(
        command, input="\n".join(lines) + "\n", text=True, capture_output=True, check=False
    )
    if process.returncode:
        raise RuntimeError(f"checkpoint driver failed ({process.returncode}): {process.stderr}")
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
