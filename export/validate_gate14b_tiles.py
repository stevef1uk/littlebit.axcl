import numpy as np
import time

original = np.load("models/gate_proj_14b_packed.npz")
tiled = np.load("models/gate14b_tiled_weights.npz")

rng = np.random.default_rng(2026)
x = rng.standard_normal((16, 5120)).astype(np.float32)

def original_factor(name):
    shape = tuple(original[f"{name}_shape"])

    bits = np.unpackbits(
        original[f"{name}_packed"].astype("<i4").view(np.uint8),
        axis=1,
        bitorder="little"
    )[:, :shape[1]]

    return 1.0 - 2.0 * bits.astype(np.float32)

def tiled_matmul(x, name):
    K, N = tiled[f"{name}_matrix_shape"]
    width = int(tiled["tile_width"])
    outputs = []

    for i, start in enumerate(range(0, N, width)):
        n = min(width, N-start)

        bits = np.unpackbits(
            tiled[f"{name}_tile{i:03d}"],
            bitorder="little"
        )[:K*n].reshape(K,n)

        w = 1.0 - 2.0 * bits.astype(np.float32)
        outputs.append(x @ w)

    return np.concatenate(outputs, axis=1)

start = time.perf_counter()

V = original_factor("V")
U = original_factor("U")

a = x * original["v2"]
scale = original["v1"] * original["u2"]

ref_v = a @ V.T
ref = ((ref_v * scale) @ U.T) * original["u1"]

test_v = tiled_matmul(a, "V")
test = tiled_matmul(test_v * scale, "U") * original["u1"]

for name, a, b in (
    ("V factor", ref_v, test_v),
    ("Full projection", ref, test),
):
    error = np.linalg.norm(a-b)/np.linalg.norm(a)
    cosine = np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b))

    print(name)
    print("  Relative error:", error)
    print("  Cosine:", cosine)

    np.testing.assert_allclose(
        a, b, rtol=1e-3, atol=1e-3
    )

print("Full projection validation PASS")
print("Elapsed seconds:", time.perf_counter()-start)
