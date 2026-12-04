import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

parser = argparse.ArgumentParser()
parser.add_argument("--layer", type=int, required=True)
parser.add_argument(
    "--projection",
    choices=["gate", "up"],
    required=True
)
args = parser.parse_args()

DEVICE = "cuda"
BATCH = 64

torch.backends.cuda.matmul.allow_tf32 = False

projection = args.projection + "_proj"

root = Path("checkpoints/Qwen2.5-Coder-14B-Instruct")

checkpoint_path = Path(
    f"training/checkpoints/layer_{args.layer:02d}/"
    f"{projection}/best.pt"
)

data_path = Path(
    f"training/activations/layer_{args.layer:02d}/"
    "real_coding_v1"
)

key = (
    f"model.layers.{args.layer}.mlp."
    f"{projection}.weight"
)

index = json.loads(
    (root / "model.safetensors.index.json").read_text()
)

with safe_open(
    str(root / index["weight_map"][key]),
    framework="pt",
    device="cpu"
) as f:
    W = f.get_tensor(key).to(
        DEVICE, dtype=torch.float32
    )

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

assert checkpoint["projection"] == key

state = checkpoint["student"]

print("Checkpoint step:", checkpoint["step"])
print("Teacher projection:", key)
print("Checkpoint keys:", list(state.keys()))

def unpack(name):
    packed = state[name + "_packed"].to(
        DEVICE, dtype=torch.int64
    )

    shape = tuple(
        int(v) for v in state[name + "_shape"]
    )

    shifts = torch.arange(
        32, device=DEVICE, dtype=torch.int64
    )

    bits = (
        (packed.unsqueeze(-1) >> shifts) & 1
    )

    signs = 1.0 - 2.0 * bits.float()

    signs = signs.reshape(
        shape[0], -1
    )[:, :shape[1]].contiguous()

    assert tuple(signs.shape) == shape

    return signs

U = unpack("U")
V = unpack("V")

v1 = state["v1"].to(DEVICE).float()
v2 = state["v2"].to(DEVICE).float()
u1 = state["u1"].to(DEVICE).float()
u2 = state["u2"].to(DEVICE).float()

print("U shape:", tuple(U.shape))
print("V shape:", tuple(V.shape))
print("Binary rank:", V.shape[0])
print("U positive fraction:", (U > 0).float().mean().item())
print("V positive fraction:", (V > 0).float().mean().item())

payload_bytes = sum(
    state[name].numel() *
    state[name].element_size()
    for name in [
        "U_packed", "V_packed",
        "v1", "v2", "u1", "u2"
    ]
)

print("Packed payload MiB:", payload_bytes / 2**20)
print("Actual bits per weight:",
      8 * payload_bytes / W.numel())

if "latent_parameters" in checkpoint:
    latent = checkpoint["latent_parameters"]

    for name, binary in [("U", U), ("V", V)]:
        expected = torch.where(
            latent[name].to(DEVICE) >= 0,
            1.0, -1.0
        )

        mismatch = (
            expected != binary
        ).float().mean().item()

        print(f"{name} packed/latent mismatch:", mismatch)

        assert mismatch == 0.0

del checkpoint, state

results = {}

with torch.inference_mode():

    for split in ["validation", "test"]:

        X = torch.load(
            data_path / f"{split}.pt",
            weights_only=True
        ).to(DEVICE)

        error_energy = 0.0
        teacher_energy = 0.0
        cosine_sum = 0.0
        token_errors = []
        token_energies = []

        for x in X.split(BATCH):

            target = x @ W.T

            pred = (
                (((x * v2) @ V.T) * (v1 * u2))
                @ U.T
            ) * u1

            diff = pred - target

            assert torch.isfinite(pred).all()

            error_energy += diff.square().sum().item()
            teacher_energy += target.square().sum().item()

            cosine_sum += F.cosine_similarity(
                pred, target, dim=-1
            ).sum().item()

            energy = target.square().sum(dim=-1)

            relative = (
                diff.square().sum(dim=-1)
                / energy.clamp_min(1e-12)
            ).sqrt()

            token_errors.append(relative.cpu())
            token_energies.append(energy.cpu())

        errors = torch.cat(token_errors)
        energies = torch.cat(token_energies)

        top_count = max(1, len(energies) // 100)

        result = {
            "tokens": len(X),
            "relative_rmse":
                (error_energy / teacher_energy) ** 0.5,
            "normalized_mse":
                error_energy / teacher_energy,
            "cosine": cosine_sum / len(X),
            "token_error_mean": errors.mean().item(),
            "token_error_median": errors.median().item(),
            "token_error_p95":
                torch.quantile(errors, 0.95).item(),
            "token_error_p99":
                torch.quantile(errors, 0.99).item(),
            "token_error_max": errors.max().item(),
            "top_1pct_token_energy_fraction":
                (energies.topk(top_count).values.sum()
                 / energies.sum()).item(),
        }

        results[split] = result

        print(f"\n=== {split.upper()} ===")
        print(json.dumps(result, indent=2))

        del X

out = Path(
    f"training/evaluation/layer_{args.layer:02d}/"
    f"{projection}/packed_evaluation.json"
)

with out.open("x") as f:
    json.dump(results, f, indent=2)

print("\nSaved:", out)
print("PACKED PROJECTION EVALUATION COMPLETE")
