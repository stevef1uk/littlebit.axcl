from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open

ROOT = Path("models/up_qat_v1")
DEVICE = "cuda"

torch.backends.cuda.matmul.allow_tf32 = False

data = np.load(
    ROOT / "up_proj_14b_packed.npz"
)

def unpack(name):
    p = torch.from_numpy(
        data[name + "_packed"]
    ).to(DEVICE, torch.int32)

    rows, cols = map(
        int, data[name + "_shape"]
    )

    shifts = torch.arange(
        32, device=DEVICE, dtype=torch.int32
    )

    bits = ((p.unsqueeze(-1) >> shifts) & 1)
    bits = bits.reshape(rows, -1)[:, :cols]

    return 1.0 - 2.0 * bits.float()

def scale(name):
    return torch.from_numpy(
        data[name]
    ).to(DEVICE, torch.float32)

U = unpack("U")
V = unpack("V")

u1 = scale("u1")
u2 = scale("u2")
v1 = scale("v1")
v2 = scale("v2")

shard = Path(
    "checkpoints/Qwen2.5-Coder-14B-Instruct/"
    "model-00001-of-00006.safetensors"
)

with safe_open(
    str(shard), framework="pt", device="cpu"
) as f:
    W = f.get_tensor(
        "model.layers.0.mlp.up_proj.weight"
    ).to(DEVICE, torch.float32)

x = torch.load(
    "training/activations/real_coding_v1/test.pt",
    weights_only=True
).float()

assert tuple(x.shape) == (4096, 5120)

student_outputs = []
teacher_outputs = []

with torch.inference_mode():

    for batch in x.split(64):

        xb = batch.to(DEVICE)

        h = (xb * v2) @ V.T
        z = (h * (v1 * u2)) @ U.T

        student_outputs.append(
            (z * u1).cpu()
        )

        teacher_outputs.append(
            (xb @ W.T).cpu()
        )

student = torch.cat(student_outputs)
teacher = torch.cat(teacher_outputs)

error = (
    (student - teacher).norm()
    / teacher.norm()
).item()

print("Samples:", len(x))
print("Student shape:", tuple(student.shape))
print("Teacher shape:", tuple(teacher.shape))
print("Relative error:", error)

assert abs(error - 0.27417949129726904) < 0.0001

path = ROOT / "real_test_reference.npz"

np.savez(
    path,
    input=x.numpy(),
    student=student.numpy(),
    teacher=teacher.numpy()
)

print("Reference archive:", path)
print("Size MiB:", path.stat().st_size / 2**20)

print("\nREAL QAT REFERENCE EXPORT PASS")
