import time
import numpy as np
import axengine as axe

K = 1024
N = 1024

session = axe.InferenceSession(
    "models/binary_s8lut_1024_scaled.axmodel",
    providers=["AXCLRTExecutionProvider"]
)

print("=== FUSED BINARY MATMUL NPU TEST ===")

for t in session.get_inputs():
    print("INPUT:", t.name, t.shape, t.dtype)

for t in session.get_outputs():
    print("OUTPUT:", t.name, t.shape, t.dtype)

rng = np.random.default_rng(2026)

errors = []
cosines = []
previous = None

print("\n=== DYNAMIC WEIGHT VALIDATION ===")

for i in range(10):

    packed = rng.integers(
        0, 256,
        size=(1, K * N // 8),
        dtype=np.int32).astype(np.uint8
    )

    x = rng.standard_normal(
        (1, K)
    ).astype(np.float32)

    weights = 1.0 - 2.0 * np.unpackbits(
        packed.astype(np.uint8),
        axis=1,
        bitorder="little"
    ).astype(np.float32)

    weights = weights.reshape(K, N)

    expected = (x @ weights).astype(np.float64)

    feed = {
        "packed": packed,
        "input": x
    }

    actual = session.run(
        None, feed
    )[0].copy().astype(np.float64)

    assert actual.shape == expected.shape
    assert np.isfinite(actual).all()

    a = actual.ravel()
    b = expected.ravel()

    error = np.linalg.norm(a - b) / np.linalg.norm(b)

    cosine = np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

    errors.append(error)
    cosines.append(cosine)

    if previous is not None:
        assert not np.array_equal(actual, previous)

    previous = actual.copy()

    print(
        f"Test {i+1:02d}: "
        f"relative_error={error:.6f} "
        f"cosine={cosine:.6f}"
    )

print("\nMean relative error:", np.mean(errors))
print("Worst relative error:", np.max(errors))
print("Mean cosine:", np.mean(cosines))
print("Minimum cosine:", np.min(cosines))

# Hold activations fixed and change only weights.
y1 = session.run(None, feed)[0].copy()

flipped = {
    "packed": 255 - packed,
    "input": x
}

y2 = session.run(None, flipped)[0].copy()

# Complementing every bit negates every weight.
flip_error = (
    np.linalg.norm(y1 + y2) /
    max(np.linalg.norm(y1), 1e-12)
)

print("Weight inversion relative error:", flip_error)

print("\n=== PERFORMANCE ===")

for _ in range(10):
    session.run(None, feed)

times = []

for _ in range(100):
    start = time.perf_counter()
    session.run(None, feed)
    times.append(
        (time.perf_counter() - start) * 1000
    )

mean = np.mean(times)

print("Minimum ms:", np.min(times))
print("Median ms:", np.median(times))
print("Mean ms:", mean)
print("P95 ms:", np.percentile(times, 95))
print("Maximum ms:", np.max(times))

print("Million weights/sec:",
      K * N / mean / 1000)

print("Executions/sec:", 1000 / mean)

print("\nBENCHMARK COMPLETE")
