import json
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(4)

OUT = Path("models/hybrid_mlp_v1")
OUT.mkdir(parents=True, exist_ok=True)

print("Loading original MLP inputs")

x = torch.load(
    "training/activations/real_coding_v1/validation.pt",
    map_location="cpu",
    weights_only=True
)

assert isinstance(x, torch.Tensor)
assert x.shape == (4096, 5120)

print("Loading compensated down references")

data = torch.load(
    "training/activations/swiglu_joint_v1/validation.pt",
    map_location="cpu",
    weights_only=True,
    mmap=True
)

hidden = data["student_hidden"]
teacher = data["teacher_output"]

assert hidden.shape == (4096, 13824)
assert teacher.shape == (4096, 5120)

print("Loading compensated dense down weights")

ckpt = torch.load(
    "training/checkpoints/"
    "down_proj_14b_dense_compensating_best.pt",
    map_location="cpu",
    weights_only=True
)

W = ckpt["student"]["weight"].float().cuda()

del ckpt

assert W.shape == (5120, 13824)

torch.backends.cuda.matmul.allow_tf32 = False

print("Computing simulated hybrid MLP reference")

with torch.inference_mode():

    student = torch.cat([
        (xb.float().cuda() @ W.T).cpu()
        for xb in hidden.split(64)
    ])

teacher = teacher.float()

relative_error = (
    torch.linalg.vector_norm(student - teacher)
    / torch.linalg.vector_norm(teacher)
).item()

cosine = torch.nn.functional.cosine_similarity(
    student, teacher, dim=1
).mean().item()

print("Reference relative error:", relative_error)
print("Reference cosine:", cosine)

assert abs(relative_error - 0.129275098) < 0.0001

path = OUT / "validation_reference.npz"

np.savez(
    path,
    input=x.float().numpy(),
    student_hidden=hidden.float().numpy(),
    student=student.numpy(),
    teacher=teacher.numpy()
)

metadata = {
    "samples": len(x),
    "input_shape": list(x.shape),
    "hidden_shape": list(hidden.shape),
    "output_shape": list(teacher.shape),
    "student_vs_teacher_error": relative_error,
    "student_vs_teacher_cosine": cosine,
    "down_headroom": [2.0, 16.0]
}

(OUT / "reference_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print(json.dumps(metadata, indent=2))
print("Reference MiB:", path.stat().st_size / 2**20)
print("HYBRID MLP REFERENCE COMPLETE")
