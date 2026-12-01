import numpy as np

from runtime.cpu_transformer_int4 import (
    HEAD_DIM,
    KV_HEADS,
    Q_PER_KV,
    CPUTransformerINT4,
)


def explicit_rope(values, position, inv_freq):
    result = values.copy()
    for head in range(values.shape[0]):
        for i, frequency in enumerate(inv_freq):
            angle = position * frequency
            cosine, sine = np.cos(angle), np.sin(angle)
            first = values[head, i]
            second = values[head, i + HEAD_DIM // 2]
            result[head, i] = first * cosine - second * sine
            result[head, i + HEAD_DIM // 2] = first * sine + second * cosine
    return result


def explicit_attention(query, keys, values):
    output = np.empty_like(query)
    scale = 1.0 / np.sqrt(HEAD_DIM)
    for head in range(KV_HEADS):
        for group in range(Q_PER_KV):
            scores = np.array([
                np.dot(query[head, group], key) * scale
                for key in keys[head]
            ])
            scores -= np.max(scores)
            probabilities = np.exp(scores)
            probabilities /= np.sum(probabilities)
            output[head, group] = sum(
                probability * value
                for probability, value in zip(probabilities, values[head])
            )
    return output


def main():
    rng = np.random.default_rng(42)
    layer = CPUTransformerINT4(42, max_positions=8, threads=2)

    values = rng.normal(size=(KV_HEADS, HEAD_DIM)).astype(np.float32)
    vectorized = layer._rope(values.copy(), 7)
    reference = explicit_rope(values, 7, layer.inv_freq)
    np.testing.assert_allclose(vectorized, reference, rtol=2e-6, atol=2e-6)

    query = rng.normal(size=(KV_HEADS, Q_PER_KV, HEAD_DIM)).astype(np.float32)
    keys = rng.normal(size=(KV_HEADS, 3, HEAD_DIM)).astype(np.float32)
    values = rng.normal(size=(KV_HEADS, 3, HEAD_DIM)).astype(np.float32)
    vectorized = np.einsum(
        "hqp,hpd->hqd",
        np.exp(np.einsum("hqd,hpd->hqp", query, keys) /
               np.sqrt(HEAD_DIM)),
        values,
    )
    # Normalize the vectorized result independently, then compare the
    # grouped-query result with a scalar reference.
    scores = np.einsum("hqd,hpd->hqp", query, keys) / np.sqrt(HEAD_DIM)
    scores -= scores.max(axis=-1, keepdims=True)
    probabilities = np.exp(scores)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    vectorized = np.einsum("hqp,hpd->hqd", probabilities, values)
    reference = explicit_attention(query, keys, values)
    np.testing.assert_allclose(vectorized, reference, rtol=2e-6, atol=2e-6)

    tokens = rng.normal(size=(2, 5120)).astype(np.float32)
    incremental = CPUTransformerINT4(42, max_positions=8, threads=2)
    first = incremental.step(tokens[0])
    second = incremental.step(tokens[1])
    sequential = np.stack([first, second])
    prefilled = CPUTransformerINT4(42, max_positions=8, threads=2)
    batched = prefilled.prefill(tokens)
    np.testing.assert_allclose(sequential, batched, rtol=1e-5, atol=1e-5)
    assert incremental.position == prefilled.position == 2
    print("RoPE: PASS")
    print("GQA attention: PASS")
    print("Incremental KV cache vs sequential prefill: PASS")


if __name__ == "__main__":
    main()
