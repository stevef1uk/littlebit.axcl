import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from compressed_mlp import grouped_quantize

parser = argparse.ArgumentParser()
parser.add_argument("--layer", type=int, required=True)
args = parser.parse_args()

L = args.layer
assert 1 <= L < 48

torch.backends.cuda.matmul.allow_tf32 = False

BASE = Path(f"training/checkpoints/layer_{L:02d}")
EVAL = Path(f"training/evaluation/layer_{L:02d}")
OUT = Path(f"models/littlebit_compact_v1/layer_{L:02d}")

JOINT = BASE / "swiglu_joint_v1/best.pt"
DOWN = BASE / "down_proj_dense_v1/best.pt"
CAL = EVAL / "swiglu_joint_v1/residual_fp32_v1.json"

if OUT.exists():
    raise FileExistsError(OUT)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()

arrays = {}

calibration = json.loads(CAL.read_text())
config = calibration["configurations"]["residual_V_2_1"]

assert calibration["layer"] == L
assert config["passes"] == [2, 1]

print("=== EXPORTING BINARY FACTORS ===")

joint = torch.load(
    JOINT, map_location="cpu", weights_only=True
)

joint_step = joint["step"]
assert joint_step == calibration["joint_step"]

for branch in ("gate", "up"):
    entry = joint["branches"][branch]
    assert entry["projection"] == (
        f"model.layers.{L}.mlp.{branch}_proj.weight"
    )

    state = entry["student"]

    for name in ("U_packed", "V_packed"):
        tensor = state[name]
        assert tensor.dtype == torch.int32

        arrays[f"{branch}_{name}"] = (
            tensor.contiguous().numpy().copy()
        )

    for name in ("u1", "u2", "v1", "v2"):
        tensor = state[name]
        assert tensor.dtype == torch.float32
        assert torch.isfinite(tensor).all()

        arrays[f"{branch}_{name}"] = (
            tensor.contiguous().numpy().copy()
        )

    assert state["U_shape"].tolist() == [13824, 3712]
    assert state["V_shape"].tolist() == [3712, 5120]

    print(branch, "exported")

del joint, state, entry, tensor

print("\n=== PACKING INT4 DOWN ===")

down = torch.load(
    DOWN, map_location="cpu", weights_only=True
)

assert down["projection"] == (
    f"model.layers.{L}.mlp.down_proj.weight"
)

down_step = down["step"]

weight = down["student"]["weight"].cuda().float()
del down

assert weight.shape == (5120, 13824)
assert torch.isfinite(weight).all()

groups = weight.reshape(5120, 432, 32)

scales = (
    groups.abs().amax(dim=-1, keepdim=True) / 7
).clamp_min(2**-24).half()

codes = torch.round(
    groups / scales.float()
).clamp(-7, 7).to(torch.int8)

# Signed two's-complement INT4.
# Even columns in low nibble, odd in high nibble.
nibbles = codes.to(torch.int16) & 15

packed = (
    nibbles[..., 0::2]
    | (nibbles[..., 1::2] << 4)
).to(torch.uint8)

arrays["down_packed"] = (
    packed.reshape(5120, 6912).cpu().numpy()
)

arrays["down_scales"] = (
    scales.squeeze(-1).cpu().numpy()
)

print("\n=== INT4 ROUND-TRIP CHECK ===")

low = (packed & 15).to(torch.int16)
high = (packed >> 4).to(torch.int16)

decoded = torch.stack(
    (low, high), dim=-1
).reshape_as(codes)

decoded = torch.where(
    decoded >= 8, decoded - 16, decoded
)

assert torch.equal(decoded.to(torch.int8), codes)

restored = (
    decoded.float() * scales.float()
).reshape_as(weight)

reference = grouped_quantize(weight, 4, 32)

assert torch.equal(restored, reference)

print("INT4 codes: EXACT")
print("Reconstructed weights: EXACT")

payload = sum(a.nbytes for a in arrays.values())

assert payload == 57604096

print("\n=== WRITING COMPACT ARTIFACT ===")

OUT.mkdir(parents=True, exist_ok=False)

weights_path = OUT / "weights.npz"

np.savez(weights_path, **arrays)

with np.load(weights_path, allow_pickle=False) as saved:
    assert set(saved.files) == set(arrays)

    for name, array in arrays.items():
        assert saved[name].dtype == array.dtype
        assert saved[name].shape == array.shape
        assert np.array_equal(saved[name], array)

print("NPZ round trip: EXACT")

manifest = {
    "format": "littlebit_compact_v1",
    "layer": L,
    "hidden_size": 5120,
    "intermediate_size": 13824,
    "rank": 3712,
    "joint_step": joint_step,
    "down_step": down_step,
    "binary_encoding": "int32_lsb_first_0_positive",
    "gate_up_scale_dtype": "float32",
    "down_encoding": "signed_int4_even_low_nibble",
    "down_group_size": 32,
    "down_scale_dtype": "float16",
    "weight_gain": calibration["weight_gain"],
    "passes": config["passes"],
    "gate_scales": config["gate_scales"],
    "up_scales": config["up_scales"],
    "payload_bytes": payload,
    "payload_mib": payload / 2**20,
    "weights_sha256": sha256(weights_path),
    "source_sha256": {
        "joint": sha256(JOINT),
        "down": sha256(DOWN),
        "calibration": sha256(CAL)
    },
    "arrays": {
        name: {
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "bytes": array.nbytes
        }
        for name, array in arrays.items()
    }
}

with (OUT / "manifest.json").open("x") as f:
    json.dump(manifest, f, indent=2)

print("Payload bytes:", payload)
print("Payload MiB:", payload / 2**20)
print("NPZ bytes:", weights_path.stat().st_size)
print("Compression ratio:", 405 * 2**20 / payload)
print("SHA256:", manifest["weights_sha256"])
print("Saved:", OUT)
print("COMPACT EXPORT COMPLETE")
