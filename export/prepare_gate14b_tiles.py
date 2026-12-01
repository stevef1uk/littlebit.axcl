import numpy as np
from pathlib import Path

TILE = 256

data = np.load("models/gate_proj_14b_packed.npz")
result = {}

for name in ("V", "U"):
    shape = tuple(data[f"{name}_shape"])
    packed = data[f"{name}_packed"]

    # Recover original binary matrix [out, in].
    bits = np.unpackbits(
        packed.astype("<i4").view(np.uint8),
        axis=1,
        bitorder="little"
    )[:, :shape[1]]

    assert bits.shape == shape

    # Verify original packed representation.
    recovered = np.packbits(
        bits, axis=1, bitorder="little"
    )

    np.testing.assert_array_equal(
        recovered,
        packed.astype("<i4").view(np.uint8)
    )

    # MatMul orientation: [in, out].
    bits = bits.T

    K, N = bits.shape

    print(f"\n{name}: K={K}, N={N}")

    total = 0

    for i, start in enumerate(range(0, N, TILE)):
        block = bits[:, start:start+TILE]

        encoded = np.packbits(
            block.ravel(),
            bitorder="little"
        )

        result[f"{name}_tile{i:03d}"] = encoded
        total += encoded.nbytes

    result[f"{name}_matrix_shape"] = np.array([K,N])

    print("Tiles:", (N+TILE-1)//TILE)
    print("Packed bytes:", total)
    print("Packed MiB:", total/1048576)

for name in ("u1", "u2", "v1", "v2"):
    result[name] = data[name]

result["rank_scale"] = data["v1"] * data["u2"]
result["tile_width"] = np.array(TILE)

path = Path("models/gate14b_tiled_weights.npz")
np.savez(path, **result)

print("\nArchive MiB:", path.stat().st_size/1048576)
print("Packing validation PASS")
