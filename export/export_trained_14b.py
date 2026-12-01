import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import onnx

torch.set_num_threads(8)

ROOT = Path("/workspace")
MODELS = ROOT / "models"

checkpoint = torch.load(
    ROOT / "training/checkpoints/gate_proj_14b_best.pt",
    map_location="cpu",
    weights_only=True
)

s = checkpoint["student"]

print("=== TRAINED LITTLEBIT-2 EXPORT ===")
print("Checkpoint step:", checkpoint["step"])

# Preserve original packed representation
packed = {
    name: s[name].numpy()
    for name in (
        "U_packed", "V_packed",
        "U_shape", "V_shape",
        "u1", "u2", "v1", "v2"
    )
}

packed_path = MODELS / "gate_proj_14b_packed.npz"
np.savez(packed_path, **packed)

print("Packed archive MiB:",
      packed_path.stat().st_size / 2**20)

# Samsung LittleBit packing:
# LSB first, +1 = 0, -1 = 1
def unpack_binary(packed_tensor, shape_tensor):
    rows, cols = map(int, shape_tensor.tolist())

    words = packed_tensor.numpy().astype(
        np.uint32, copy=False
    )

    shifts = np.arange(32, dtype=np.uint32)

    bits = (
        (words[..., None] >> shifts) & 1
    ).reshape(rows, -1)[:, :cols]

    values = 1.0 - 2.0 * bits.astype(np.float32)

    return torch.from_numpy(values.copy())

U = unpack_binary(s["U_packed"], s["U_shape"])
V = unpack_binary(s["V_packed"], s["V_shape"])

print("U shape:", tuple(U.shape))
print("V shape:", tuple(V.shape))
print("U values:", torch.unique(U).tolist())
print("V values:", torch.unique(V).tolist())

assert U.shape == (13824, 3712)
assert V.shape == (3712, 5120)
assert torch.all((U == 1) | (U == -1))
assert torch.all((V == 1) | (V == -1))

# Verify lossless binary round trip
def verify_roundtrip(values, original):
    bits = (values.numpy() < 0).astype(np.uint8)

    restored = np.packbits(
        bits, axis=1, bitorder="little"
    )

    original_bytes = original.numpy().astype(
        "<i4", copy=False
    ).view(np.uint8)

    np.testing.assert_array_equal(
        restored, original_bytes
    )

verify_roundtrip(U, s["U_packed"])
verify_roundtrip(V, s["V_packed"])

print("Binary round-trip: PASS")

# Inference-only LittleBit projection
class TrainedProjection(nn.Module):
    def __init__(self):
        super().__init__()

        self.register_buffer("U", U)
        self.register_buffer("V", V)

        for name in ("u1", "u2", "v1", "v2"):
            self.register_buffer(
                name, s[name].float()
            )

    def forward(self, x):
        x = x * self.v2
        x = x @ self.V.T
        x = x * (self.v1 * self.u2)
        x = x @ self.U.T
        return x * self.u1

model = TrainedProjection().eval()

# Load original teacher
from safetensors import safe_open

root = ROOT / "checkpoints/Qwen2.5-Coder-14B-Instruct"
key = checkpoint["projection"]

index = json.loads(
    (root / "model.safetensors.index.json").read_text()
)

with safe_open(
    str(root / index["weight_map"][key]),
    framework="pt",
    device="cpu"
) as f:
    W = f.get_tensor(key).float()

# Reproduce QAT validation inputs exactly
g = torch.Generator(device="cuda")
g.manual_seed(2026)

x_val = torch.randn(
    256, 5120, device="cuda", generator=g
).cpu()

with torch.no_grad():
    student = model(x_val)
    teacher = x_val @ W.T

    error = (
        torch.linalg.vector_norm(student - teacher)
        / torch.linalg.vector_norm(teacher)
    ).item()

    cosine = torch.nn.functional.cosine_similarity(
        student.flatten(),
        teacher.flatten(),
        dim=0
    ).item()

print("Recovered validation error:", error)
print("Recovered validation cosine:", cosine)

# Compare against saved best training metric
history = json.loads(
    (ROOT / "training/evaluation/"
     "gate_proj_14b_history.json").read_text()
)

best = min(history, key=lambda r: r["relative_error"])

print("Expected best error:", best["relative_error"])

assert abs(error - best["relative_error"]) < 0.002, \
    "Export does not reproduce trained checkpoint"

print("Checkpoint reconstruction: PASS")

# Static batch-one ONNX for NPU decoding
rng = np.random.default_rng(2026)

x = torch.from_numpy(
    rng.standard_normal((1, 5120)).astype(np.float32)
)

with torch.no_grad():
    y_student = model(x)
    y_teacher = x @ W.T

onnx_path = MODELS / "gate_proj_14b.onnx"

torch.onnx.export(
    model,
    x,
    str(onnx_path),
    input_names=["input"],
    output_names=["output"],
    opset_version=17,
    dynamo=False,
    do_constant_folding=True
)

graph = onnx.load(str(onnx_path))
onnx.checker.check_model(graph)

print("ONNX operators:",
      [n.op_type for n in graph.graph.node])

print("ONNX size MiB:",
      onnx_path.stat().st_size / 2**20)

# Save hardware comparison data
np.savez(
    MODELS / "gate_proj_14b_reference.npz",
    input=x.numpy(),
    student=y_student.numpy(),
    teacher=y_teacher.numpy()
)

# Generate compiler calibration samples
cal = ROOT / "calibration/gate14b"

for i in range(64):
    sample = rng.standard_normal(
        (1, 5120)
    ).astype(np.float32)

    np.save(cal / f"sample_{i:03d}.npy", sample)

print("\nEXPORT COMPLETE")
