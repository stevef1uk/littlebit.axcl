import sys
import time
from pathlib import Path

import numpy as np
import axengine as axe

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from runtime.resident_weights import ResidentWeights

K = N = 2048

session = axe.InferenceSession(
    "models/binary_s8lut_2048_blocked.axmodel",
    providers=["AXCLRTExecutionProvider"]
)

resident = ResidentWeights(session)
rng = np.random.default_rng(2026)

packed = rng.integers(
    0, 256, size=(1, 16, 32768),
    dtype=np.int32
).astype(np.uint8)

inputs = [
    rng.standard_normal((1, K)).astype(np.float32)
    for _ in range(100)
]

print("=== RESIDENT WEIGHT VALIDATION ===")

references = [
    session.run(
        None, {"packed": packed, "input": x}
    )[0]
    for x in inputs[:10]
]

t = time.perf_counter()
resident.set_weights(packed)
print("One-time upload ms:",
      (time.perf_counter() - t) * 1000)

for i, (x, ref) in enumerate(
    zip(inputs[:10], references)
):
    y = resident.run(x)[0]
    error = np.max(np.abs(y - ref))
    print(f"Test {i+1:02d}: max_error={error}")
    np.testing.assert_array_equal(y, ref)

print("VALIDATION PASS")

# Verify that replacing resident weights works.
x = inputs[0]
inverted = 255 - packed

ref = session.run(
    None, {"packed": inverted, "input": x}
)[0]

resident.set_weights(inverted)
np.testing.assert_array_equal(
    resident.run(x)[0], ref
)

print("WEIGHT REPLACEMENT PASS")

def benchmark(name, fn):
    for x in inputs[:10]:
        fn(x)

    times = []

    for x in inputs:
        t = time.perf_counter()
        fn(x)
        times.append(
            (time.perf_counter() - t) * 1000
        )

    mean = np.mean(times)

    print(f"\n=== {name} ===")
    print("Minimum ms:", np.min(times))
    print("Median ms:", np.median(times))
    print("Mean ms:", mean)
    print("P95 ms:", np.percentile(times, 95))
    print("Million weights/sec:", K*N/mean/1000)

    return mean

standard_ms = benchmark(
    "STANDARD AXENGINE",
    lambda x: session.run(
        None, {"packed": packed, "input": x}
    )
)

# Standard inference can overwrite the input buffer.
# Explicitly restore resident weights before timing.
resident.set_weights(packed)

resident_ms = benchmark(
    "RESIDENT WEIGHTS",
    resident.run
)

print("\n=== COMPARISON ===")
print("Latency saved ms:", standard_ms-resident_ms)
print("Speedup:", standard_ms/resident_ms)
print("Latency reduction %:",
      100*(1-resident_ms/standard_ms))

print("BENCHMARK COMPLETE")
