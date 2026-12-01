import time
import numpy as np
import axengine as axe

rng = np.random.default_rng(2026)

x = rng.integers(
    -128, 128, (16, 256),
    dtype=np.int16
).astype(np.int8)

y = rng.integers(
    -128, 128, (1024, 256),
    dtype=np.int16
).astype(np.int8)

reference = x.astype(np.int32) @ y.astype(np.int32).T

for dtype in ["fp32", "u8"]:
    print(f"\n=== ALIGNED {dtype.upper()} ===")

    try:
        session = axe.InferenceSession(
            f"models/sdk_matmul/matmul_aligned_{dtype}.axmodel",
            providers=["AXCLRTExecutionProvider"]
        )

        for m in session.get_inputs():
            print("Input:", m.name, m.shape, m.dtype)

        for m in session.get_outputs():
            print("Output:", m.name, m.shape, m.dtype)

        t = time.perf_counter()
        result = session.run(None, {"X": x, "Y": y})[0]

        print("First execution ms:",
              (time.perf_counter() - t) * 1000)

        if dtype == "u8":
            expected = np.clip(
                np.rint(reference / 32768.0) + 128,
                0, 255
            ).astype(np.uint8)
        else:
            expected = reference.astype(np.float32)

        error = (
            result.astype(np.float64) -
            expected.astype(np.float64)
        )

        print("Shape:", result.shape)
        print("Dtype:", result.dtype)
        print("Range:", result.min(), result.max())
        print("Max absolute error:", np.abs(error).max())
        print("Exact match:", np.array_equal(result, expected))
        print("EXECUTION PASS")

    except Exception as e:
        print("EXECUTION FAIL:", repr(e))
