import sys
import time
import math
import torch
import torch.nn as nn

from safetensors import safe_open

sys.path.insert(0, "/workspace/LittleBit")

from quantization.utils import quant_util
from quantization.modules.littlebit import LittleBitLinear
from quantization.functions.binary import _STEBinary

torch.set_float32_matmul_precision("highest")

DEVICE = "cuda"
SEED = 42


import json
from pathlib import Path

root = Path(
    "/workspace/checkpoints/"
    "Qwen2.5-Coder-14B-Instruct"
)

key = "model.layers.0.mlp.gate_proj.weight"

index = json.loads(
    (root / "model.safetensors.index.json").read_text()
)

shard = root / index["weight_map"][key]

print("Loading shard:", shard.name)

with safe_open(
    str(shard), framework="pt", device="cpu"
) as f:
    W = f.get_tensor(key).to(
        device=DEVICE, dtype=torch.float32
    )

b, a = W.shape

print("=== LITTLEBIT-2 14B BENCHMARK ===")
print("GPU:", torch.cuda.get_device_name(0))
print("Weight:", key)
print("Shape:", tuple(W.shape))
print("Parameters:", W.numel())

torch.manual_seed(SEED)

# Fixed test inputs for all configurations.
x = torch.randn(256, a, device=DEVICE)
reference = x @ W.T

def metrics(actual, expected):
    diff = actual - expected

    return {
        "relative_error": (
            torch.linalg.norm(diff)
            / torch.linalg.norm(expected)
        ).item(),
        "rmse": diff.square().mean().sqrt().item(),
        "cosine": torch.nn.functional.cosine_similarity(
            actual.flatten(),
            expected.flatten(),
            dim=0
        ).item()
    }

def benchmark(bits, use_itq, iterations=50):
    torch.manual_seed(SEED)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Start with a conventional pretrained linear layer.
    layer = nn.Linear(
        a, b, bias=False, device=DEVICE
    )

    with torch.no_grad():
        layer.weight.copy_(W)

    # Convert using the upstream LittleBit class.
    layer.__class__ = LittleBitLinear

    torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.no_grad():
        layer.__quant_convert__(
            do_train=True,
            quant_func=_STEBinary.apply,
            eff_bit=bits,
            residual=False,
            use_itq=use_itq,
            itq_n_iter=iterations
        )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    layer.eval()

    with torch.no_grad():
        output = layer(x)

        U = layer.quantize(layer.U)
        V = layer.quantize(layer.V)

        reconstructed = (
            (U * (layer.u1.T @ layer.u2))
            @
            (V * (layer.v1.T @ layer.v2))
        )

        wm = metrics(reconstructed, W)
        am = metrics(output, reference)

    rank = layer.split_dim

    # Packed binary factors, padded to 32 bits per row.
    binary_bytes = (
        rank * math.ceil(a / 32) * 4
        + b * math.ceil(rank / 32) * 4
    )

    # Four scale vectors stored as BF16.
    scale_bytes = 2 * (a + b + 2 * rank)

    packed_bytes = binary_bytes + scale_bytes

    result = {
        "method": "LittleBit-2" if use_itq else "LittleBit",
        "target_bits": bits,
        "itq_iterations": iterations if use_itq else 0,
        "rank": rank,
        "actual_packed_bits": packed_bytes * 8 / W.numel(),
        "packed_mib": packed_bytes / 2**20,
        "weight_error": wm["relative_error"],
        "weight_cosine": wm["cosine"],
        "activation_error": am["relative_error"],
        "activation_rmse": am["rmse"],
        "activation_cosine": am["cosine"],
        "init_seconds": elapsed,
        "peak_vram_mib": (
            torch.cuda.max_memory_allocated() / 2**20
        )
    }

    print("\n" + "=" * 50)

    for k, v in result.items():
        print(f"{k}: {v}")

    del layer, output, reconstructed, U, V
    torch.cuda.empty_cache()

    return result


results = []

results.append(benchmark(1.0, False, 0))

for iterations in (5, 10, 20, 50):
    results.append(
        benchmark(1.0, True, iterations)
    )

for r in results:
    print(
        "ITQ iterations:", r["itq_iterations"],
        "Activation error:", r["activation_error"],
        "Cosine:", r["activation_cosine"],
        "Seconds:", r["init_seconds"]
    )

print("\n=== COMPARISON SUMMARY ===")

print(
    f"{'Method':<14}"
    f"{'Bits':>7}"
    f"{'Rank':>7}"
    f"{'W error':>12}"
    f"{'Act error':>12}"
    f"{'Act cosine':>12}"
    f"{'Time(s)':>10}"
)

for r in results:
    print(
        f"{r['method']:<14}"
        f"{r['target_bits']:>7.2f}"
        f"{r['rank']:>7}"
        f"{r['weight_error']:>12.6f}"
        f"{r['activation_error']:>12.6f}"
        f"{r['activation_cosine']:>12.6f}"
        f"{r['init_seconds']:>10.3f}"
    )

import json

with open(
    "/workspace/benchmarks/itq_convergence_14b_results.json", "w"
) as f:
    json.dump(results, f, indent=2)

print("\nBENCHMARK COMPLETE")
