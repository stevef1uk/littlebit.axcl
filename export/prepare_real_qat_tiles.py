from pathlib import Path
import numpy as np
import json

ROOT = Path("models/real_qat_v1")
WIDTH = 256

data = np.load(
    ROOT / "gate_proj_14b_packed.npz"
)

result = {}
summary = {}

for factor in ("V", "U"):

    packed = data[factor + "_packed"]
    rows, cols = map(
        int, data[factor + "_shape"]
    )

    raw = np.ascontiguousarray(
        packed.astype("<i4")
    ).view(np.uint8)

    bits = np.unpackbits(
        raw.reshape(rows, -1),
        axis=1,
        bitorder="little"
    )[:, :cols]

    # Validate original binary representation.
    repacked = np.packbits(
        bits,
        axis=1,
        bitorder="little"
    )

    assert np.array_equal(
        repacked,
        raw.reshape(rows, -1)
    )

    # MatMul expects [input, output].
    matrix = np.ascontiguousarray(bits.T)

    total_bytes = 0
    count = 0

    for start in range(0, rows, WIDTH):

        tile = matrix[:, start:start+WIDTH]

        tile_packed = np.packbits(
            tile.reshape(-1),
            bitorder="little"
        )

        recovered = np.unpackbits(
            tile_packed,
            bitorder="little"
        ).reshape(tile.shape)

        assert np.array_equal(
            recovered, tile
        )

        key = f"{factor}_tile{count:03d}"

        result[key] = tile_packed

        total_bytes += tile_packed.nbytes
        count += 1

    result[factor + "_matrix_shape"] = (
        np.array(matrix.shape, dtype=np.int64)
    )

    summary[factor] = {
        "matrix_shape": list(matrix.shape),
        "tiles": count,
        "packed_bytes": total_bytes
    }

    print(factor, summary[factor])

for name in ("u1", "u2", "v1", "v2"):
    result[name] = data[name].astype(np.float32)

result["rank_scale"] = (
    result["v1"] * result["u2"]
)

result["tile_width"] = np.array(
    WIDTH, dtype=np.int64
)

assert summary["V"]["tiles"] == 15
assert summary["U"]["tiles"] == 54

assert summary["V"]["packed_bytes"] == 2375680
assert summary["U"]["packed_bytes"] == 6414336

path = ROOT / "gate14b_tiled_weights.npz"

np.savez(path, **result)

summary["total_binary_bytes"] = sum(
    summary[f]["packed_bytes"]
    for f in ("V", "U")
)

summary["archive_bytes"] = path.stat().st_size

(ROOT / "tile_metadata.json").write_text(
    json.dumps(summary, indent=2)
)

print(json.dumps(summary, indent=2))
print("\nREAL QAT TILE PACKING PASS")
