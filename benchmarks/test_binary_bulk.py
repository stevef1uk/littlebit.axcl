import time
import json
from pathlib import Path

import numpy as np
import axengine as axe

rng = np.random.default_rng(42)
results = []

print("=== AX8850 BULK BINARY DECODING ===")

for n in (1024, 16384, 65536, 262144):

    print(f"\n=== {n:,} BINARY WEIGHTS ===")

    path = Path(f"models/binary_bulk_{n}.axmodel")

    session = axe.InferenceSession(
        str(path),
        providers=["AXCLRTExecutionProvider"]
    )

    packed = rng.integers(
        0, 256,
        size=(1, n // 8),
        dtype=np.int32
    )

    expected = 1.0 - 2.0 * np.unpackbits(
        packed.astype(np.uint8),
        axis=1,
        bitorder="little"
    ).astype(np.float32)

    feed = {"packed": packed}

    actual = session.run(None, feed)[0].copy()

    assert actual.shape == expected.shape
    assert np.isfinite(actual).all()

    errors = int(np.count_nonzero(
        np.sign(actual) != expected
    ))

    corrected = actual / np.float32(0.9960785)

    max_error = float(np.max(
        np.abs(corrected - expected)
    ))

    print("Sign mismatches:", errors)
    print("Corrected max error:", max_error)

    for _ in range(10):
        session.run(None, feed)

    times = []

    for _ in range(100):
        start = time.perf_counter()
        session.run(None, feed)

        times.append(
            (time.perf_counter() - start) * 1000
        )

    median = float(np.median(times))
    mean = float(np.mean(times))
    p95 = float(np.percentile(times, 95))
    throughput = n * 1000 / mean

    result = {
        "weights": n,
        "sign_errors": errors,
        "corrected_max_error": max_error,
        "median_ms": median,
        "mean_ms": mean,
        "p95_ms": p95,
        "weights_per_second": throughput
    }

    results.append(result)

    print(f"Median: {median:.4f} ms")
    print(f"Mean:   {mean:.4f} ms")
    print(f"P95:    {p95:.4f} ms")
    print(f"Throughput: {throughput / 1e6:.3f} M weights/s")

    del session

print("\n=== SUMMARY ===")

baseline = results[0]["weights_per_second"]

print(f"{'Weights':>10} {'Mean ms':>10} "
      f"{'M weights/s':>14} {'Speedup':>10} {'Errors':>8}")

for r in results:
    print(
        f"{r['weights']:>10,} "
        f"{r['mean_ms']:>10.4f} "
        f"{r['weights_per_second']/1e6:>14.3f} "
        f"{r['weights_per_second']/baseline:>9.2f}x "
        f"{r['sign_errors']:>8}"
    )

Path("benchmarks/binary_bulk_results.json").write_text(
    json.dumps(results, indent=2)
)

print("\nBENCHMARK COMPLETE")
