import sys
import time
from pathlib import Path

import numpy as np
import axengine as axe

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from runtime.resident_profile import ResidentWeights

rng = np.random.default_rng(2026)

for n, model in (
    (512, "binary_fused_s8lut"),
    (1024, "binary_s8lut_1024_scaled"),
    (2048, "binary_s8lut_2048_blocked"),
):
    print(f"\n=== {n} x {n} ===")

    session = axe.InferenceSession(
        f"models/{model}.axmodel",
        providers=["AXCLRTExecutionProvider"]
    )

    resident = ResidentWeights(session)

    shape = next(
        t.shape for t in session.get_inputs()
        if t.name == "packed"
    )

    packed = rng.integers(
        0, 256, size=shape, dtype=np.int32
    ).astype(np.uint8)

    x = rng.standard_normal(
        (1, n)
    ).astype(np.float32)

    ref = session.run(
        None, {"packed": packed, "input": x}
    )[0]

    resident.set_weights(packed)

    np.testing.assert_array_equal(
        resident.run(x)[0], ref
    )

    for _ in range(10):
        resident.run(x)

    samples = []
    elapsed = []

    for _ in range(100):
        t = time.perf_counter()
        resident.run(x)
        elapsed.append(
            (time.perf_counter()-t)*1000
        )
        samples.append(resident.timings.copy())

    means = np.mean(samples, axis=0)
    total = np.mean(elapsed)

    for name, value in zip(
        ("Context + upload", "NPU execute", "Download"),
        means
    ):
        print(f"{name:20s}: {value:.6f} ms")

    print(f"Other overhead      : {total-sum(means):.6f} ms")
    print(f"Total latency       : {total:.6f} ms")
    print(f"Million weights/sec : {n*n/total/1000:.2f}")

print("\nBENCHMARK COMPLETE")
