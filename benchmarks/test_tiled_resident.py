import sys
import time
import numpy as np
import axengine as axe

sys.path.insert(0, ".")

from runtime.resident_tiled import ResidentWeights

K = N = 2048
rng = np.random.default_rng(2026)

bits = rng.integers(
    0, 2, size=(K, N), dtype=np.uint8
)

weights = 1.0 - 2.0 * bits.astype(np.float32)

inputs = [
    rng.standard_normal((1, K)).astype(np.float32)
    for _ in range(100)
]

references = [x @ weights for x in inputs[:10]]

results = {}
predictions = {}

for label, model in (
    ("Original", "binary_s8lut_2048_blocked"),
    ("Tiled", "binary_tiled_2048"),
):
    print(f"\n=== {label.upper()} ===")

    session = axe.InferenceSession(
        f"models/{model}.axmodel",
        providers=["AXCLRTExecutionProvider"]
    )

    resident = ResidentWeights(session)
    packed = {}

    for meta in session.get_inputs():
        print(meta.name, meta.shape, meta.dtype)

        if meta.name == "input":
            continue

        if label == "Original":
            block = bits
        else:
            tile = int(meta.name.split("_")[0][4:])
            block = bits[:, tile*512:(tile+1)*512]

        packed[meta.name] = np.ascontiguousarray(
            np.packbits(
                block.ravel(), bitorder="little"
            ).reshape(meta.shape)
        )

    print("Packed bytes:",
          sum(v.nbytes for v in packed.values()))

    resident.set_weights(packed)

    errors = []
    cosines = []
    predictions[label] = []

    for x, ref in zip(inputs[:10], references):
        y = resident.run(x)[0]
        predictions[label].append(y.copy())

        errors.append(
            np.linalg.norm(y-ref)/np.linalg.norm(ref)
        )

        cosines.append(
            np.sum(y*ref) /
            (np.linalg.norm(y)*np.linalg.norm(ref))
        )

    print("Mean relative error:", np.mean(errors))
    print("Worst relative error:", np.max(errors))
    print("Mean cosine:", np.mean(cosines))

    standard = session.run(
        None, {**packed, "input": inputs[0]}
    )[0]

    resident.set_weights(packed)

    np.testing.assert_array_equal(
        resident.run(inputs[0])[0], standard
    )

    print("Resident validation PASS")

    for x in inputs[:10]:
        resident.run(x)

    elapsed = []
    execution = []

    for x in inputs:
        t = time.perf_counter()
        resident.run(x)
        elapsed.append(
            (time.perf_counter()-t)*1000
        )
        execution.append(resident.timings[1])

    mean = np.mean(elapsed)
    results[label] = mean

    print(f"Mean latency ms: {mean:.6f}")
    print(f"Execute ms: {np.mean(execution):.6f}")
    print(f"P95 ms: {np.percentile(elapsed,95):.6f}")
    print(f"Billion weights/sec: {K*N/mean/1e6:.6f}")

print("\n=== FINAL COMPARISON ===")

differences = [
    np.max(np.abs(a-b))
    for a, b in zip(
        predictions["Original"],
        predictions["Tiled"]
    )
]

print("Maximum output difference:", max(differences))
print("Speedup:", results["Original"]/results["Tiled"])
print("Latency reduction %:",
      100*(1-results["Tiled"]/results["Original"]))

print("BENCHMARK COMPLETE")
