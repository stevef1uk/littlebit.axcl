import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from safetensors import safe_open
from swiglu_simulator import Projection, NAMES

DEVICE = "cuda"
BATCH_SIZE = 128

torch.backends.cuda.matmul.allow_tf32 = False

ROOT = Path("checkpoints/Qwen2.5-Coder-14B-Instruct")
DATA = Path("training/activations/real_coding_v1")
OUT = Path("training/activations/swiglu_joint_v1")

OUT.mkdir(parents=True, exist_ok=True)

index = json.loads(
    (ROOT / "model.safetensors.index.json").read_text()
)

def load_weight(name):

    key = f"model.layers.0.mlp.{name}.weight"

    shard = ROOT / index["weight_map"][key]

    with safe_open(
        str(shard),
        framework="pt",
        device="cpu"
    ) as f:
        w = f.get_tensor(key).to(
            DEVICE, dtype=torch.float32
        )

    print(name, tuple(w.shape), w.dtype)

    return w

print("Loading teacher projections")

WG = load_weight("gate_proj")
WU = load_weight("up_proj")
WD = load_weight("down_proj")

assert WG.shape == (13824, 5120)
assert WU.shape == (13824, 5120)
assert WD.shape == (5120, 13824)

print("\nLoading packed student projections")

gate = Projection(
    "models/real_qat_v1",
    "gate_proj_14b_packed.npz"
)

up = Projection(
    "models/up_qat_v1",
    "up_proj_14b_packed.npz"
)

calibration = json.loads(
    Path(
        "models/swiglu_joint_v1/"
        "joint_calibration_results.json"
    ).read_text()
)

gs = [
    calibration["gate_scales"][name]
    for name in NAMES
]

us = [
    calibration["up_scales"][name]
    for name in NAMES
]

print("Gate scales:", gs)
print("Up scales:", us)

results = {}

@torch.inference_mode()
def prepare(split, expected_samples):

    print(f"\n=== PREPARING {split.upper()} ===")

    start = time.perf_counter()

    x = torch.load(
        DATA / f"{split}.pt",
        map_location="cpu",
        weights_only=True
    ).float()

    assert x.shape == (expected_samples, 5120)

    n = len(x)

    teacher_hidden = torch.empty(
        (n, 13824), dtype=torch.float32
    )

    student_hidden = torch.empty(
        (n, 13824), dtype=torch.float32
    )

    teacher_output = torch.empty(
        (n, 5120), dtype=torch.float32
    )

    hidden_error = 0.0
    hidden_energy = 0.0

    mlp_error = 0.0
    mlp_energy = 0.0

    hardware_error = 0.0
    student_energy = 0.0

    cosine_sum = 0.0

    for offset in range(0, n, BATCH_SIZE):

        xb = x[offset:offset+BATCH_SIZE].to(DEVICE)

        # Original teacher SwiGLU.
        gt = xb @ WG.T
        ut = xb @ WU.T
        ht = F.silu(gt) * ut

        # Exact packed student reference.
        gr = gate.reference(xb)
        ur = up.reference(xb)
        hr = F.silu(gr) * ur

        # Hardware-simulated student SwiGLU.
        gq = gate.simulate(xb, gs)
        uq = up.simulate(xb, us)
        hs = F.silu(gq) * uq

        # Original teacher MLP output.
        yt = ht @ WD.T

        # Baseline: upstream approximation with
        # the original uncompressed down projection.
        ys = hs @ WD.T

        for t in (ht, hs, yt, ys):
            assert torch.isfinite(t).all()

        end = offset + len(xb)

        teacher_hidden[offset:end] = ht.cpu()
        student_hidden[offset:end] = hs.cpu()
        teacher_output[offset:end] = yt.cpu()

        hidden_error += (
            (hs - ht).square().sum().item()
        )

        hidden_energy += ht.square().sum().item()

        mlp_error += (
            (ys - yt).square().sum().item()
        )

        mlp_energy += yt.square().sum().item()

        hardware_error += (
            (hs - hr).square().sum().item()
        )

        student_energy += hr.square().sum().item()

        cosine_sum += F.cosine_similarity(
            ys, yt, dim=-1
        ).sum().item()

        if end % 4096 == 0 or end == n:
            print(
                f"{split}: {end}/{n}",
                flush=True
            )

    destination = OUT / f"{split}.pt"

    torch.save({
        "teacher_hidden": teacher_hidden,
        "student_hidden": student_hidden,
        "teacher_output": teacher_output
    }, destination)

    result = {
        "samples": n,

        "swiglu_student_vs_teacher_error":
            (hidden_error / hidden_energy) ** 0.5,

        "swiglu_simulated_vs_reference_error":
            (hardware_error / student_energy) ** 0.5,

        "mlp_error_with_original_down":
            (mlp_error / mlp_energy) ** 0.5,

        "mlp_cosine_with_original_down":
            cosine_sum / n,

        "seconds":
            time.perf_counter() - start,

        "file_mib":
            destination.stat().st_size / 2**20,

        "peak_vram_mib":
            torch.cuda.max_memory_allocated() / 2**20
    }

    print(json.dumps(result, indent=2))

    return result

results["train"] = prepare("train", 32768)

results["validation"] = prepare(
    "validation", 4096
)

results["gate_scales"] = dict(zip(NAMES, gs))
results["up_scales"] = dict(zip(NAMES, us))

path = OUT / "preparation_results.json"

path.write_text(json.dumps(results, indent=2))

print("\n=== ACTIVATION PREPARATION RESULTS ===")
print(json.dumps(results, indent=2))

print("\nSaved:", path)
print("DOWN ACTIVATION PREPARATION COMPLETE")
