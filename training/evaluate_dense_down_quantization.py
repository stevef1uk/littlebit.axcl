import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from safetensors import safe_open

DEVICE = "cuda"
BATCH_SIZE = 128

torch.backends.cuda.matmul.allow_tf32 = False

ROOT = Path("checkpoints/Qwen2.5-Coder-14B-Instruct")

DATA = Path(
    "training/activations/swiglu_joint_v1"
)

OUT = Path("training/evaluation")
OUT.mkdir(parents=True, exist_ok=True)

key = "model.layers.0.mlp.down_proj.weight"

index = json.loads(
    (ROOT / "model.safetensors.index.json").read_text()
)

with safe_open(
    str(ROOT / index["weight_map"][key]),
    framework="pt",
    device="cpu"
) as f:
    original = f.get_tensor(key).to(
        DEVICE, dtype=torch.float32
    )

checkpoint = torch.load(
    "training/checkpoints/"
    "down_proj_14b_dense_compensating_best.pt",
    map_location="cpu",
    weights_only=True
)

compensated = checkpoint["student"]["weight"].to(
    DEVICE, dtype=torch.float32
)

print("Checkpoint step:", checkpoint["step"])

del checkpoint

assert original.shape == (5120, 13824)
assert compensated.shape == original.shape

data = torch.load(
    DATA / "validation.pt",
    map_location="cpu",
    weights_only=True
)

x = data["student_hidden"].to(DEVICE)
y = data["teacher_output"].to(DEVICE)

del data

assert x.shape == (4096, 13824)
assert y.shape == (4096, 5120)

print("Validation inputs:", tuple(x.shape))
print("Validation targets:", tuple(y.shape))


@torch.inference_mode()
def quantize_weight(w, bits, group_size):

    rows, cols = w.shape

    assert cols % group_size == 0

    groups = w.reshape(
        rows, cols // group_size, group_size
    )

    qmax = 2**(bits - 1) - 1

    scale = (
        groups.abs().amax(dim=-1, keepdim=True)
        / qmax
    ).clamp_min(1e-12)

    # Simulate FP16 scale storage.
    scale = scale.half().float().clamp_min(
        2**-24
    )

    q = torch.round(
        groups / scale
    ).clamp(-qmax, qmax)

    dequantized = (
        q * scale
    ).reshape(rows, cols)

    payload_bytes = (
        w.numel() * bits // 8
        + scale.numel() * 2
    )

    return dequantized, payload_bytes


@torch.inference_mode()
def evaluate(w, reference):

    squared_error = 0.0
    teacher_energy = 0.0

    quant_error = 0.0
    reference_energy = 0.0

    cosine_sum = 0.0
    token_errors = []

    for xb, yb in zip(
        x.split(BATCH_SIZE),
        y.split(BATCH_SIZE)
    ):

        pred = xb @ w.T
        ref = xb @ reference.T

        diff = pred - yb

        squared_error += diff.square().sum().item()
        teacher_energy += yb.square().sum().item()

        quant_error += (
            (pred - ref).square().sum().item()
        )

        reference_energy += ref.square().sum().item()

        cosine_sum += F.cosine_similarity(
            pred, yb, dim=-1
        ).sum().item()

        token_errors.append(
            diff.norm(dim=-1)
            / yb.norm(dim=-1).clamp_min(1e-12)
        )

    token_errors = torch.cat(token_errors)

    return {
        "mlp_relative_error":
            (squared_error / teacher_energy)**0.5,

        "quantization_relative_error":
            (quant_error / reference_energy)**0.5,

        "mean_cosine":
            cosine_sum / len(x),

        "mean_token_error":
            token_errors.mean().item(),

        "p95_token_error":
            torch.quantile(token_errors, 0.95).item(),

        "worst_token_error":
            token_errors.max().item()
    }


results = []

start = time.perf_counter()

for name, weight in (
    ("original", original),
    ("compensated", compensated)
):

    print(f"\n=== {name.upper()} ===")

    for bits, group in (
        (32, None),
        (16, None),
        (8, 13824),
        (8, 128),
        (4, 13824),
        (4, 128),
        (4, 64),
        (4, 32)
    ):

        if bits == 32:
            wq = weight
            payload = weight.numel() * 4

        elif bits == 16:
            wq = weight.bfloat16().float()
            payload = weight.numel() * 2

        else:
            wq, payload = quantize_weight(
                weight, bits, group
            )

        result = {
            "weights": name,
            "bits": bits,
            "group_size": group,
            "payload_mib": payload / 2**20,
            **evaluate(wq, weight)
        }

        results.append(result)

        print(json.dumps(result, indent=2))

        del wq

torch.cuda.synchronize()

path = OUT / "dense_down_quantization_results.json"

path.write_text(json.dumps({
    "results": results,
    "seconds": time.perf_counter() - start,
    "peak_vram_mib":
        torch.cuda.max_memory_allocated() / 2**20
}, indent=2))

print("\n=== QUANTIZATION SUMMARY ===")

for r in results:

    print(
        f"{r['weights']:12s} "
        f"bits={r['bits']:2d} "
        f"group={str(r['group_size']):>5s} "
        f"error={r['mlp_relative_error']:.6f} "
        f"quant_error={r['quantization_relative_error']:.6f} "
        f"cosine={r['mean_cosine']:.6f} "
        f"MiB={r['payload_mib']:.3f}"
    )

print("\nSaved:", path)
print("DENSE DOWN QUANTIZATION COMPLETE")
