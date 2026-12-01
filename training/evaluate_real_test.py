import os
import sys
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from safetensors import safe_open

os.environ["LOCAL_RANK"] = "0"

sys.path.insert(0, "/workspace/LittleBit")

from quantization.utils import quant_util
from quantization.modules.littlebit import LittleBitLinear

DEVICE = "cuda"
SEED = 42
BATCH = 64

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cuda.matmul.allow_tf32 = False

ROOT = Path(
    "checkpoints/Qwen2.5-Coder-14B-Instruct"
)

DATA = Path(
    "training/activations/real_coding_v1"
)

OUT = Path("training/evaluation")
OUT.mkdir(parents=True, exist_ok=True)

print("Loading original teacher projection")

with safe_open(
    str(ROOT / "model-00001-of-00006.safetensors"),
    framework="pt",
    device="cpu"
) as f:
    W = f.get_tensor(
        "model.layers.0.mlp.gate_proj.weight"
    ).to(DEVICE, torch.float32)

print("Teacher shape:", tuple(W.shape))

x = torch.load(
    DATA / "test.pt",
    weights_only=True
).to(DEVICE)

assert x.shape == (4096, 5120)
assert torch.isfinite(x).all()

print("Independent test shape:", tuple(x.shape))

class PackedProjection:

    def __init__(self, path):

        state = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        state = state["student"]

        def unpack(name):

            packed = state[name + "_packed"].to(
                DEVICE, torch.int32
            )

            rows, cols = [
                int(v)
                for v in state[name + "_shape"]
            ]

            shifts = torch.arange(
                32, device=DEVICE,
                dtype=torch.int32
            )

            bits = (
                (packed.unsqueeze(-1) >> shifts) & 1
            )

            bits = bits.reshape(rows, -1)[:, :cols]

            return 1.0 - 2.0 * bits.float()

        self.V = unpack("V")
        self.U = unpack("U")

        self.v2 = state["v2"].to(DEVICE)
        self.v1 = state["v1"].to(DEVICE)
        self.u2 = state["u2"].to(DEVICE)
        self.u1 = state["u1"].to(DEVICE)

        del state

    def __call__(self, x):

        h = (x * self.v2) @ self.V.T
        h = h * (self.v1 * self.u2)

        return (h @ self.U.T) * self.u1


@torch.inference_mode()
def evaluate(name, model):

    print("\nEvaluating:", name, flush=True)

    squared_error = 0.0
    teacher_energy = 0.0
    cosine_values = []
    relative_values = []

    torch.cuda.synchronize()
    start = time.perf_counter()

    for i in range(0, len(x), BATCH):

        xb = x[i:i+BATCH]

        teacher = xb @ W.T
        student = model(xb)

        assert torch.isfinite(student).all()

        diff = student - teacher

        squared_error += diff.square().sum().item()
        teacher_energy += teacher.square().sum().item()

        cosine_values.append(
            F.cosine_similarity(
                student, teacher, dim=-1
            ).cpu()
        )

        relative_values.append(
            (
                diff.norm(dim=-1) /
                teacher.norm(dim=-1).clamp_min(1e-12)
            ).cpu()
        )

    torch.cuda.synchronize()

    cos = torch.cat(cosine_values)
    rel = torch.cat(relative_values)

    result = {
        "name": name,
        "samples": len(x),
        "relative_error": (
            squared_error / teacher_energy
        ) ** 0.5,
        "normalized_mse": (
            squared_error / teacher_energy
        ),
        "mean_token_relative_error": rel.mean().item(),
        "p95_token_relative_error": torch.quantile(
            rel, 0.95
        ).item(),
        "worst_token_relative_error": rel.max().item(),
        "mean_cosine": cos.mean().item(),
        "minimum_cosine": cos.min().item(),
        "elapsed_seconds": time.perf_counter()-start,
    }

    print(json.dumps(result, indent=2))

    return result


results = []

torch.cuda.reset_peak_memory_stats()

for name, filename in [
    ("synthetic_best", "gate_proj_14b_best.pt"),
    ("synthetic_final", "gate_proj_14b_final.pt"),
    ("direct_real_best", "gate_proj_14b_real_best.pt"),
    ("direct_real_final", "gate_proj_14b_real_final.pt"),
    ("continued_real_best", "gate_proj_14b_resume_best.pt"),
    ("continued_real_final", "gate_proj_14b_resume_final.pt"),
]:

    model = PackedProjection(
        Path("training/checkpoints") / filename
    )

    results.append(evaluate(name, model))

    del model
    torch.cuda.empty_cache()

print("\n=== INDEPENDENT TEST SUMMARY ===")

for r in results:

    print(
        r["name"],
        "error:", round(r["relative_error"]*100, 4),
        "%",
        "cosine:", round(r["mean_cosine"], 6)
    )

print("Peak GPU MiB:",
      torch.cuda.max_memory_allocated()/2**20)

with open(OUT / "real_activation_test_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nINDEPENDENT TEST EVALUATION PASS")
