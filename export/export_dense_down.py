import json
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import onnx

ROOT = Path("/workspace")

CHECKPOINT = ROOT / (
    "training/checkpoints/"
    "down_proj_14b_dense_compensating_best.pt"
)

DATA = ROOT / "training/activations/swiglu_joint_v1"
OUT = ROOT / "models/dense_down_v1"
CAL = ROOT / "calibration/dense_down_v1"

OUT.mkdir(parents=True, exist_ok=True)
CAL.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(4)

print("Loading checkpoint:", CHECKPOINT)

ckpt = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=True
)

print("Checkpoint keys:", list(ckpt.keys()))

state = ckpt["student"]

print("Student keys:", list(state.keys()))

W = state["weight"].detach().float().contiguous()

assert W.shape == (5120, 13824), W.shape
assert torch.isfinite(W).all()

print("Weight shape:", tuple(W.shape))
print("Checkpoint step:", ckpt.get("step"))
print("Weight dtype:", W.dtype)
print("Weight min:", W.min().item())
print("Weight max:", W.max().item())
print("Weight std:", W.std().item())

model = nn.Linear(
    13824,
    5120,
    bias=False
)

with torch.no_grad():
    model.weight.copy_(W)

model.eval()

print("\nExporting ONNX")

dummy = torch.zeros(
    1, 13824,
    dtype=torch.float32
)

onnx_path = OUT / "down_proj_compensated.onnx"

torch.onnx.export(
    model,
    dummy,
    str(onnx_path),
    input_names=["input"],
    output_names=["output"],
    opset_version=17,
    do_constant_folding=True
)

graph = onnx.load(str(onnx_path))
graph.ir_version = 8

onnx.checker.check_model(graph)
onnx.save(graph, str(onnx_path))

print("ONNX operators:",
      [n.op_type for n in graph.graph.node])

print("ONNX size MiB:",
      onnx_path.stat().st_size / 2**20)

del graph

print("\nPreparing calibration dataset")

train = torch.load(
    DATA / "train.pt",
    map_location="cpu",
    weights_only=True,
    mmap=True
)

x_train = train["student_hidden"]

assert x_train.shape == (32768, 13824)

rng = np.random.default_rng(2033)

indices = rng.choice(
    len(x_train),
    size=128,
    replace=False
)

tar_path = CAL / "input.tar"

with tarfile.open(tar_path, "w") as tar:
    for i, idx in enumerate(indices):
        sample = (
            x_train[int(idx):int(idx)+1]
            .float()
            .contiguous()
            .numpy()
        )

        assert np.isfinite(sample).all()

        path = CAL / f"{i:04d}.npy"

        np.save(path, sample)

        tar.add(path, arcname=path.name)

print("Calibration samples:", len(indices))
print("Calibration archive:", tar_path)

del train, x_train

print("\nPreparing validation references")

val = torch.load(
    DATA / "validation.pt",
    map_location="cpu",
    weights_only=True,
    mmap=True
)

x = val["student_hidden"].float()
teacher = val["teacher_output"].float()

assert x.shape == (4096, 13824)
assert teacher.shape == (4096, 5120)

start = time.perf_counter()

with torch.inference_mode():
    model = model.cuda()

    outputs = []

    for xb in x.split(128):
        outputs.append(
            model(xb.cuda()).cpu()
        )

    student = torch.cat(outputs)

error = (
    torch.linalg.vector_norm(student - teacher)
    / torch.linalg.vector_norm(teacher)
).item()

print("Validation relative error:", error)

assert abs(error - 0.129275098) < 0.0001, error

reference_path = OUT / "validation_reference.npz"

np.savez(
    reference_path,
    input=x.numpy(),
    student=student.numpy(),
    teacher=teacher.numpy()
)

metadata = {
    "checkpoint": str(CHECKPOINT),
    "checkpoint_step": int(ckpt.get("step", -1)),
    "weight_shape": list(W.shape),
    "weight_dtype": str(W.dtype),
    "weight_payload_mib": W.numel() * 4 / 2**20,
    "onnx_size_mib": onnx_path.stat().st_size / 2**20,
    "calibration_samples": len(indices),
    "calibration_seed": 2033,
    "validation_samples": len(x),
    "validation_relative_error": error,
    "reference_size_mib": (
        reference_path.stat().st_size / 2**20
    ),
    "validation_seconds": time.perf_counter() - start
}

(OUT / "export_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n=== EXPORT METADATA ===")
print(json.dumps(metadata, indent=2))

print("\nDENSE DOWN ONNX EXPORT COMPLETE")
