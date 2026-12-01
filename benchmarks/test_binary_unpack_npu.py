import time
from pathlib import Path

import numpy as np
import axengine as axe

path = Path("models/binary_unpack_lut.axmodel")

session = axe.InferenceSession(
    str(path),
    providers=["AXCLRTExecutionProvider"]
)

print("=== NPU BINARY UNPACKING TEST ===")

for t in session.get_inputs():
    print("INPUT:", t.name, t.shape, t.dtype)

for t in session.get_outputs():
    print("OUTPUT:", t.name, t.shape, t.dtype)

errors = 0

# Exhaustively test all 256 possible bytes
for start in (0, 128):
    packed = np.arange(
        start, start + 128, dtype=np.int32
    ).reshape(1, 128)

    expected = 1.0 - 2.0 * np.unpackbits(
        packed.astype(np.uint8),
        axis=1,
        bitorder="little"
    ).astype(np.float32)

    actual = session.run(
        None, {"packed": packed}
    )[0].copy()

    assert actual.shape == expected.shape
    assert np.isfinite(actual).all()

    mismatch = np.count_nonzero(actual != expected)
    errors += mismatch

    print("Bytes tested:", start, "-", start + 127)
    print("Exact mismatches:", mismatch)
    print("Maximum error:",
          np.max(np.abs(actual - expected)))
    print("Output values:", np.unique(actual))

print("\n=== VALIDATION ===")
print("Byte values tested: 256")
print("Binary weights tested: 2048")
print("Total mismatches:", errors)
print("Lossless unpacking:",
      "PASS" if errors == 0 else "FAIL")

# Benchmark
rng = np.random.default_rng(42)

packed = rng.integers(
    0, 256, size=(1, 128), dtype=np.int32
)

feed = {"packed": packed}

for _ in range(10):
    session.run(None, feed)

times = []

for _ in range(200):
    start = time.perf_counter()
    session.run(None, feed)
    times.append(
        (time.perf_counter() - start) * 1000
    )

print("\n=== PERFORMANCE ===")
print("Median ms:", np.median(times))
print("Mean ms:", np.mean(times))
print("P95 ms:", np.percentile(times, 95))
print("Unpacked weights/sec:",
      1024 * 1000 / np.mean(times))

print("\nBENCHMARK COMPLETE")
