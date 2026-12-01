import time
import numpy as np
import axengine as axe

session = axe.InferenceSession(
    "models/sdk_matmul/matmul_fp32_plain.axmodel",
    providers=["AXCLRTExecutionProvider"]
)

print("=== MODEL INPUTS ===")
for m in session.get_inputs():
    print(m.name, m.shape, m.dtype)

print("=== MODEL OUTPUTS ===")
for m in session.get_outputs():
    print(m.name, m.shape, m.dtype)

rng = np.random.default_rng(2026)

print("\n=== NUMERICAL VALIDATION ===")

for amplitude in [1, 7, 31, 63, 127]:

    x = rng.integers(
        -amplitude, amplitude + 1,
        size=(16, 256),
        dtype=np.int16
    ).astype(np.int8)

    y = rng.integers(
        -amplitude, amplitude + 1,
        size=(1000, 256),
        dtype=np.int16
    ).astype(np.int8)

    reference = (
        x.astype(np.int32) @
        y.astype(np.int32).T
    ).astype(np.float32)

    result = session.run(
        None, {"X": x, "Y": y}
    )[0].astype(np.float32)

    error = result.astype(np.float64) - reference
    relative = (
        np.linalg.norm(error) /
        max(np.linalg.norm(reference.astype(np.float64)), 1e-12)
    )

    print(f"\nAmplitude: {amplitude}")
    print("Output range:", result.min(), result.max())
    print("Reference range:", reference.min(), reference.max())
    print("Max absolute error:", np.abs(error).max())
    print("Relative error:", relative)
    print("Exact match:", np.array_equal(result, reference))
    print("Finite:", np.isfinite(result).all())

print("\n=== ACCUMULATOR RANGE TEST ===")

for a, b in [(127, 127), (-128, -128), (127, -128)]:
    x = np.full((16, 256), a, dtype=np.int8)
    y = np.full((1000, 256), b, dtype=np.int8)

    result = session.run(
        None, {"X": x, "Y": y}
    )[0]

    expected = a * b * 256

    print(
        "Inputs:", a, b,
        "Expected:", expected,
        "Actual range:", result.min(), result.max(),
        "Exact:", np.all(result == expected)
    )

print("\n=== LATENCY BENCHMARK ===")

x = rng.integers(
    -128, 128, size=(16, 256),
    dtype=np.int16
).astype(np.int8)

y = rng.integers(
    -128, 128, size=(1000, 256),
    dtype=np.int16
).astype(np.int8)

feed = {"X": x, "Y": y}

for _ in range(10):
    session.run(None, feed)

times = []

for _ in range(100):
    t = time.perf_counter()
    session.run(None, feed)
    times.append((time.perf_counter() - t) * 1000)

print("Mean ms:", np.mean(times))
print("Median ms:", np.median(times))
print("P95 ms:", np.percentile(times, 95))
print("Effective GMAC/s:", 4096000 / np.mean(times) / 1e6)

print("DONE")
