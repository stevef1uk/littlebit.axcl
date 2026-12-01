import time
import numpy as np
import axengine as axe

K = 512
N = 512

INPUT_SCALE = 0.03171113133430481
WEIGHT_SCALE = 0.007843137718737125

rng = np.random.default_rng(2026)

sessions = {}

for name in ["s8lut", "fp32"]:
    sessions[name] = axe.InferenceSession(
        f"models/binary_fused_{name}.axmodel",
        providers=["AXCLRTExecutionProvider"]
    )

    print(f"\n=== {name.upper()} ===")

    for m in sessions[name].get_inputs():
        print("Input:", m.name, m.shape, m.dtype)

    for m in sessions[name].get_outputs():
        print("Output:", m.name, m.shape, m.dtype)

def relative(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return np.linalg.norm(a-b) / max(
        np.linalg.norm(b), 1e-12
    )

def cosine(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return np.dot(a,b) / max(
        np.linalg.norm(a)*np.linalg.norm(b), 1e-12
    )

errors = {"s8lut": [], "fp32": []}
cosines = {"s8lut": [], "fp32": []}
acc_errors = []

print("\n=== NUMERICAL VALIDATION ===")

for trial in range(100):

    packed = rng.integers(
        0, 256, size=(1, K*N//8),
        dtype=np.uint8
    )

    bits = np.unpackbits(
        packed, bitorder="little"
    ).reshape(K, N)

    weights = 1.0 - 2.0 * bits.astype(np.float32)

    x = rng.standard_normal(
        (1, K)
    ).astype(np.float32)

    reference = x @ weights

    xq = np.clip(
        np.rint(x / INPUT_SCALE),
        -128, 127
    ).astype(np.int32)

    wq = weights.astype(np.int32) * 127

    accumulator = xq @ wq

    quant_reference = (
        accumulator.astype(np.float64)
        * INPUT_SCALE
        * WEIGHT_SCALE
    ).astype(np.float32)

    feed = {
        "input": x,
        "packed": packed
    }

    for name, session in sessions.items():

        result = session.run(None, feed)[0]

        assert result.shape == reference.shape
        assert np.isfinite(result).all()

        errors[name].append(
            relative(result, reference)
        )

        cosines[name].append(
            cosine(result, reference)
        )

        if name == "fp32":
            acc_errors.append(
                relative(result, quant_reference)
            )

            if trial == 0:
                print("FP32 output range:",
                      result.min(), result.max())
                print("Quant reference range:",
                      quant_reference.min(),
                      quant_reference.max())
                print("Raw accumulator range:",
                      accumulator.min(),
                      accumulator.max())

for name in sessions:
    print(f"\n=== {name.upper()} ACCURACY ===")
    print("Mean relative error:",
          np.mean(errors[name]))
    print("P95 relative error:",
          np.percentile(errors[name], 95))
    print("Worst relative error:",
          np.max(errors[name]))
    print("Mean cosine:",
          np.mean(cosines[name]))

print("\n=== FP32 ACCUMULATION ACCURACY ===")
print("Mean error vs quantised reference:",
      np.mean(acc_errors))
print("Worst error vs quantised reference:",
      np.max(acc_errors))

print("\n=== LATENCY ===")

for name, session in sessions.items():

    for _ in range(10):
        session.run(None, feed)

    times = []

    for _ in range(100):
        t = time.perf_counter()
        session.run(None, feed)
        times.append(
            (time.perf_counter()-t)*1000
        )

    print(f"\n{name.upper()}")
    print("Mean ms:", np.mean(times))
    print("Median ms:", np.median(times))
    print("P95 ms:", np.percentile(times,95))
    print("Million weights/s:",
          K*N / np.mean(times) / 1000)

print("\nDONE")
