import sys
import time
import json
import numpy as np

sys.path.insert(0, ".")

from runtime.gate14b_calibrated import PackedGate14B

rng = np.random.default_rng(2027)
N = 100

data = np.load("models/gate14b_tiled_weights.npz")
model = PackedGate14B()

def unpack_factor(name):
    K, M = data[f"{name}_matrix_shape"]
    width = int(data["tile_width"])
    tiles = []

    for i, start in enumerate(range(0, M, width)):
        n = min(width, M-start)

        packed = data[f"{name}_tile{i:03d}"]

        bits = np.unpackbits(
            packed, bitorder="little"
        )[:K*n].reshape(K,n)

        tiles.append(
            1.0 - 2.0 * bits.astype(np.float32)
        )

    return np.concatenate(tiles, axis=1)

print("Reconstructing CPU reference factors")

V = unpack_factor("V")
U = unpack_factor("U")

x = rng.standard_normal(
    (N,5120)
).astype(np.float32)

a = x * model.v2
v = a @ V
h = v * model.rank_scale
u = h @ U
reference = u * model.u1

del V, U

errors = []
cosines = []
latencies = []

print("\nTesting unseen inputs")

for i in range(N):
    start = time.perf_counter()
    y = model.run(x[i:i+1])
    elapsed = (time.perf_counter()-start)*1000

    expected = reference[i:i+1]

    assert np.isfinite(y).all()

    error = np.linalg.norm(y-expected) / \
            np.linalg.norm(expected)

    cosine = np.sum(y*expected) / (
        np.linalg.norm(y) *
        np.linalg.norm(expected)
    )

    errors.append(float(error))
    cosines.append(float(cosine))
    latencies.append(elapsed)

    if (i+1) % 10 == 0:
        print(
            f"{i+1}/{N}: "
            f"error={error*100:.3f}% "
            f"cosine={cosine:.6f}"
        )

def saturation(x, scale, low, high):
    q = np.rint(x/scale)
    return float(np.mean((q<low)|(q>high)))

results = {
    "samples": N,
    "mean_relative_error": float(np.mean(errors)),
    "median_relative_error": float(np.median(errors)),
    "p95_relative_error": float(np.percentile(errors,95)),
    "worst_relative_error": float(np.max(errors)),
    "mean_cosine": float(np.mean(cosines)),
    "minimum_cosine": float(np.min(cosines)),
    "mean_latency_ms": float(np.mean(latencies)),
    "V_input_saturation": saturation(a,0.0045,-128,127),
    "V_output_saturation": saturation(v,0.35,-128,127),
    "U_input_saturation": saturation(h,0.0075,-128,127),
    "U_output_saturation": saturation(u,0.65,-128,127),
}

print("\n=== VALIDATION RESULTS ===")
print(json.dumps(results,indent=2))

with open(
    "benchmarks/gate14b_unseen_results.json","w"
) as f:
    json.dump(results,f,indent=2)

print("\nVALIDATION COMPLETE")
