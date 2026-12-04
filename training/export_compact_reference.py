import argparse
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace")

from runtime.compact_mlp import CompactMLP
from extract_layer_activations import TensorLoader, ROOT

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

parser = argparse.ArgumentParser()
parser.add_argument("--layer", type=int, required=True)
parser.add_argument("--samples", type=int, default=256)
parser.add_argument("--split", choices=["validation", "test"],
                    default="test")
args = parser.parse_args()

assert 1 <= args.layer <= 47
assert 1 <= args.samples <= 4096

layer = args.layer
tag = f"layer_{layer:02d}"

OUT = Path("benchmarks/compact_reference")
OUT.mkdir(parents=True, exist_ok=True)

ART = Path("models/littlebit_compact_v1") / tag
DATA = (
    Path("training/activations") / tag /
    "real_coding_v1" / f"{args.split}.pt"
)

stem = f"layer{layer:02d}_reference"

if args.samples != 256 or args.split != "test":
    stem += f"_{args.split}_{args.samples}"

DEST = OUT / f"{stem}.npz"
META = OUT / f"{stem}.json"

assert not DEST.exists(), DEST
assert not META.exists(), META

def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

print("=== LOADING ACTIVATIONS ===")

x = torch.load(
    DATA,
    map_location="cpu",
    weights_only=True
)

assert x.shape == (4096, 5120)
assert x.dtype == torch.float32

indices = (
    torch.arange(args.samples, dtype=torch.long)
    * len(x) // args.samples
)

assert len(indices.unique()) == args.samples

x = x[indices].contiguous()

print("Layer:", layer)
print("Split:", args.split)
print("Samples:", len(x))

print("\n=== LOADING COMPACT MLP ===")

student = CompactMLP(str(ART)).eval()

assert student.layer == layer
assert student.passes == (2, 1)

print("Gate scales:", student.gs)
print("Up scales:", student.us)
print("Passes:", student.passes)

print("\n=== LOADING TEACHER WEIGHTS ===")

loader = TensorLoader(ROOT)

weights = {
    name: loader.get(
        f"model.layers.{layer}.mlp.{name}_proj.weight"
    ).float().cuda()
    for name in ("gate", "up", "down")
}

results = {
    "input": x.numpy(),
    "sample_indices": indices.numpy(),
    "gate": [],
    "up": [],
    "swiglu_hidden": [],
    "compact_mlp_output": [],
    "teacher_mlp_output": [],
}

print("\n=== GENERATING REFERENCE OUTPUTS ===")

with torch.inference_mode():
    for i, batch in enumerate(x.split(64)):
        batch = batch.cuda()

        gate = student.gate(batch, student.gs)
        up = student.up(batch, student.us)

        hidden = F.silu(gate) * up
        compact = hidden @ student.down_weight.T

        # Exact regression against production reference.
        assert torch.equal(
            hidden, student.student_hidden(batch)
        )

        assert torch.equal(
            compact, student.forward_fp32(batch)
        )

        teacher_hidden = (
            F.silu(F.linear(batch, weights["gate"]))
            * F.linear(batch, weights["up"])
        )

        teacher = F.linear(
            teacher_hidden, weights["down"]
        )

        for name, value in (
            ("gate", gate),
            ("up", up),
            ("swiglu_hidden", hidden),
            ("compact_mlp_output", compact),
            ("teacher_mlp_output", teacher),
        ):
            assert torch.isfinite(value).all()
            results[name].append(
                value.float().cpu().numpy()
            )

        print(f"Batch {i + 1}: EXACT", flush=True)

for name in (
    "gate", "up", "swiglu_hidden",
    "compact_mlp_output", "teacher_mlp_output"
):
    results[name] = np.concatenate(results[name])

for name, value in results.items():
    assert len(value) == args.samples
    assert np.isfinite(value).all()
    print(name, value.shape, value.dtype)

a = torch.from_numpy(results["compact_mlp_output"])
b = torch.from_numpy(results["teacher_mlp_output"])

relative_error = (
    torch.linalg.vector_norm(a - b)
    / torch.linalg.vector_norm(b)
).item()

mean_cosine = F.cosine_similarity(
    a, b, dim=-1
).mean().item()

print("\n=== WRITING REFERENCE ARTIFACT ===")

temporary = DEST.with_suffix(".tmp")

with temporary.open("wb") as f:
    np.savez(f, **results)

with np.load(temporary, allow_pickle=False) as saved:
    assert set(saved.files) == set(results)

    for name, value in results.items():
        assert np.array_equal(saved[name], value)

temporary.rename(DEST)

metadata = {
    "layer": layer,
    "split": args.split,
    "source": str(DATA),
    "source_sha256": sha256(DATA),
    "compact_weights_sha256": sha256(
        ART / "weights.npz"
    ),
    "reference_sha256": sha256(DEST),
    "samples": len(indices),
    "sample_indices": indices.tolist(),
    "tf32": False,
    "batch_size": 64,
    "teacher_arithmetic": "FP32 from BF16-stored weights",
    "gate_scales": student.gs,
    "up_scales": student.us,
    "passes": list(student.passes),
    "relative_error": relative_error,
    "mean_cosine": mean_cosine,
    "arrays": {
        name: {
            "shape": list(value.shape),
            "dtype": str(value.dtype)
        }
        for name, value in results.items()
    }
}

META.write_text(json.dumps(metadata, indent=2))

print("\n=== FINAL RESULTS ===")
print("Subset relative error:", relative_error)
print("Subset mean cosine:", mean_cosine)
print("NPZ round trip: EXACT")
print("Reference SHA256:", metadata["reference_sha256"])
print("Reference size MiB:", DEST.stat().st_size / 2**20)
print("Peak VRAM MiB:", torch.cuda.max_memory_allocated() / 2**20)
print("Saved:", DEST)
print("Saved:", META)
print("REFERENCE EXPORT COMPLETE")
