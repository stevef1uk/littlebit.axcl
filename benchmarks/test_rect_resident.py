import sys
import time
from pathlib import Path

import numpy as np
import axengine as axe

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from runtime.resident_profile import ResidentWeights

K = 2048
rng = np.random.default_rng(2026)

for N in (256, 512, 1024, 2048):
    print(f"\n=== {K} x {N} ===")

    name = (
        f"binary_rect_{K}x{N}"
        if N != 2048
        else "binary_s8lut_2048_blocked"
    )

    session = axe.InferenceSession(
        f"models/{name}.axmodel",
        providers=["AXCLRTExecutionProvider"]
    )

    resident = ResidentWeights(session)

    shape = next(
        t.shape for t in session.get_inputs()
        if t.name == "packed"
    )

    errors = []
    cosines = []

    for _ in range(10):
        packed = rng.integers(
            0, 256, size=shape,
            dtype=np.int32
        ).astype(np.uint8)

        x = rng.standard_normal(
            (1, K)
        ).astype(np.float32)

        weights = (
            1.0 - 2.0 * np.unpackbits(
                packed.ravel(),
                bitorder="little"
            ).astype(np.float32)
        ).reshape(K, N)

        ref = x @ weights

        resident.set_weights(packed)
        y = resident.run(x)[0]

        errors.append(
            np.linalg.norm(y-ref)
            / np.linalg.norm(ref)
        )

        cosines.append(
            np.sum(y*ref) /
            (np.linalg.norm(y)*np.linalg.norm(ref))
        )

    print("Mean relative error:", np.mean(errors))
    print("Worst relative error:", np.max(errors))
    print("Mean cosine:", np.mean(cosines))

    standard = session.run(
        None, {"packed": packed, "input": x}
    )[0]

    resident.set_weights(packed)

    np.testing.assert_array_equal(
        resident.run(x)[0], standard
    )

    print("Resident validation PASS")

    for _ in range(10):
        resident.run(x)

    elapsed = []
    execution = []

    for _ in range(100):
        t = time.perf_counter()
        resident.run(x)
        elapsed.append(
            (time.perf_counter()-t)*1000
        )
        execution.append(resident.timings[1])

    mean = np.mean(elapsed)
    execute = np.mean(execution)

    print(f"Total latency ms: {mean:.6f}")
    print(f"Execute ms: {execute:.6f}")
    print(f"P95 ms: {np.percentile(elapsed,95):.6f}")
    print(f"Million weights/sec: {K*N/mean/1000:.2f}")
    print(f"Execute-only M/s: {K*N/execute/1000:.2f}")
    print(f"Full matrix execute estimate ms: "
          f"{execute*2048/N:.6f}")

print("\nBENCHMARK COMPLETE")
