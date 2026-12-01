import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

DEVICE = "cuda"
BATCH_SIZE = 64

torch.backends.cuda.matmul.allow_tf32 = False

ROOT = Path(
    "checkpoints/Qwen2.5-Coder-14B-Instruct"
)

CHECKPOINTS = Path("training/checkpoints")
EVAL = Path("training/evaluation")

key = "model.layers.0.mlp.up_proj.weight"

index = json.loads(
    (ROOT / "model.safetensors.index.json").read_text()
)

shard = ROOT / index["weight_map"][key]

with safe_open(
    str(shard), framework="pt", device="cpu"
) as f:
    W = f.get_tensor(key).to(
        DEVICE, dtype=torch.float32
    )

x_test = torch.load(
    "training/activations/real_coding_v1/test.pt",
    weights_only=True
).to(DEVICE)

assert W.shape == (13824, 5120)
assert x_test.shape == (4096, 5120)

print("GPU:", torch.cuda.get_device_name(0))
print("Projection:", key)
print("Teacher shape:", tuple(W.shape))
print("Independent test shape:", tuple(x_test.shape))


def unpack(packed, shape):

    shifts = torch.arange(
        32, dtype=torch.int32, device=DEVICE
    )

    packed = packed.to(DEVICE)

    bits = (
        (packed.unsqueeze(-1) >> shifts) & 1
    )

    bits = bits.reshape(shape[0], -1)
    bits = bits[:, :shape[1]]

    return 1.0 - 2.0 * bits.float()


@torch.inference_mode()
def evaluate(path):

    start = time.perf_counter()

    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    assert ckpt["projection"] == key

    state = ckpt["student"]

    U = unpack(
        state["U_packed"],
        state["U_shape"].tolist()
    )

    V = unpack(
        state["V_packed"],
        state["V_shape"].tolist()
    )

    assert U.shape == (13824, 3712)
    assert V.shape == (3712, 5120)

    u1 = state["u1"].to(DEVICE)
    u2 = state["u2"].to(DEVICE)
    v1 = state["v1"].to(DEVICE)
    v2 = state["v2"].to(DEVICE)

    # Verify packed factors against saved latent signs.
    latent = ckpt["latent_parameters"]

    for name, binary in (("U", U), ("V", V)):

        p = latent[name].to(DEVICE)

        expected = torch.where(
            p >= 0, 1.0, -1.0
        )

        assert torch.equal(binary, expected), name

    print("\nCheckpoint:", path.name)
    print("Training step:", ckpt["step"])
    print("Packed/latent sign consistency: PASS")

    step = ckpt["step"]

    del ckpt, state, latent, p, expected

    squared_error = 0.0
    teacher_energy = 0.0

    token_errors = []
    cosines = []

    for x in x_test.split(BATCH_SIZE):

        target = x @ W.T

        h = (x * v2) @ V.T
        h = h * (v1 * u2)
        pred = (h @ U.T) * u1

        assert torch.isfinite(pred).all()

        diff = pred - target

        error = diff.square().sum(dim=-1)
        energy = target.square().sum(dim=-1)

        squared_error += error.sum().item()
        teacher_energy += energy.sum().item()

        token_errors.append(
            (error / energy.clamp_min(1e-20))
            .sqrt().cpu()
        )

        cosines.append(
            F.cosine_similarity(
                pred, target, dim=-1
            ).cpu()
        )

    token_errors = torch.cat(token_errors)
    cosines = torch.cat(cosines)

    torch.cuda.synchronize()

    result = {
        "step": step,
        "samples": len(x_test),
        "relative_error":
            (squared_error / teacher_energy) ** 0.5,
        "normalized_mse":
            squared_error / teacher_energy,
        "mean_token_relative_error":
            token_errors.mean().item(),
        "p95_token_relative_error":
            torch.quantile(token_errors, 0.95).item(),
        "worst_token_relative_error":
            token_errors.max().item(),
        "mean_cosine": cosines.mean().item(),
        "minimum_cosine": cosines.min().item(),
        "elapsed_seconds":
            time.perf_counter() - start
    }

    print(json.dumps(result, indent=2))

    return result


results = {}

for name in ("best", "final"):

    path = CHECKPOINTS / (
        f"up_proj_14b_real_{name}.pt"
    )

    results[name] = evaluate(path)

    torch.cuda.empty_cache()

results["peak_vram_mib"] = (
    torch.cuda.max_memory_allocated() / 2**20
)

results["selected_checkpoint"] = "best"

output = EVAL / "up_proj_14b_test_results.json"

output.write_text(
    json.dumps(results, indent=2)
)

print("\nPeak VRAM MiB:", results["peak_vram_mib"])
print("Results saved:", output)
print("UP PROJECTION INDEPENDENT TEST PASS")
