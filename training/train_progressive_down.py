import json
import time
import shutil
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from compressed_mlp import grouped_quantize

DEVICE = "cuda"
STEPS = 1000
BATCH = 64
LR = 1e-5

DATA = Path("training/activations/layer_01/progressive_v1")
INITIAL = Path("training/checkpoints/layer_01/down_proj_dense_v1/best.pt")
OUT = Path("training/checkpoints/layer_01/down_proj_progressive_v1")
EVAL = Path("training/evaluation/layer_01/down_proj_progressive_v1")

assert not OUT.exists(), OUT
assert not EVAL.exists(), EVAL
assert shutil.disk_usage(".").free / 2**30 > 10

torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cuda.matmul.allow_tf32 = False
torch.cuda.reset_peak_memory_stats()

start = time.perf_counter()

prep = json.loads(
    (DATA / "preparation_results.json").read_text()
)

assert prep["layer"] == 1
assert prep["joint_step"] == 2000
assert prep["down_step"] == 900

checkpoint = torch.load(
    INITIAL, map_location="cpu", weights_only=True
)

assert checkpoint["step"] == 900
assert checkpoint["projection"] == "model.layers.1.mlp.down_proj.weight"

student = nn.Linear(
    13824, 5120, bias=False,
    device=DEVICE, dtype=torch.float32
)

with torch.no_grad():
    student.weight.copy_(checkpoint["student"]["weight"])

del checkpoint

optimizer = torch.optim.AdamW(
    student.parameters(), lr=LR, weight_decay=0.0
)

print("=== LOADING PROGRESSIVE DATA ===")

train = torch.load(
    DATA / "train.pt",
    map_location="cpu", weights_only=True
)

X = train["student_hidden"].to(DEVICE)
Y = train["progressive_target"].to(DEVICE)
del train

V = {
    k: v.to(DEVICE)
    for k, v in torch.load(
        DATA / "validation.pt",
        map_location="cpu", weights_only=True
    ).items()
}

assert X.shape == (32768, 13824)
assert Y.shape == (32768, 5120)
assert V["student_hidden"].shape == (4096, 13824)

for tensor in [X, Y, *V.values()]:
    assert torch.isfinite(tensor).all()

BLOCK_ENERGY = (
    prep["splits"]["train"]["teacher_block_energy"]
    / (32768 * 5120)
)

assert BLOCK_ENERGY > 0

config = {
    "layer": 1,
    "initial_checkpoint": str(INITIAL),
    "initial_step": 900,
    "joint_step": 2000,
    "dataset": str(DATA),
    "steps": STEPS,
    "batch_size": BATCH,
    "learning_rate": LR,
    "seed": 42,
    "block_energy": BLOCK_ENERGY,
    "objective": "progressive_block_reconstruction",
    "selection": "INT4_G32_block_relative_error",
    "weight_quantization_during_training": False
}

rng = torch.Generator(device=DEVICE)
rng.manual_seed(12345)

order = torch.randperm(
    len(X), generator=rng, device=DEVICE
)

cursor = 0
history = []
best_error = float("inf")


@torch.no_grad()
def measure(weight):
    error = energy = cosine = 0.0
    local_error = local_energy = 0.0
    token_errors = []

    for offset in range(0, 4096, BATCH):
        sl = slice(offset, offset + BATCH)

        h = V["student_hidden"][sl]
        r = V["pre_mlp_residual"][sl]
        teacher = V["teacher_block"][sl].float()
        local = V["local_mlp_target"][sl].float()

        mlp = (h @ weight.T).to(r.dtype)
        pred = (r + mlp).float()
        diff = pred - teacher

        error += diff.square().sum().item()
        energy += teacher.square().sum().item()

        cosine += F.cosine_similarity(
            pred, teacher, dim=-1
        ).sum().item()

        local_error += (
            (mlp.float() - local).square().sum().item()
        )

        local_energy += local.square().sum().item()

        token_errors.append((
            diff.norm(dim=-1)
            / teacher.norm(dim=-1).clamp_min(1e-12)
        ).cpu())

    tokens = torch.cat(token_errors)

    return {
        "block_error": (error / energy)**0.5,
        "block_cosine": cosine / 4096,
        "local_mlp_error": (local_error / local_energy)**0.5,
        "p95_token_error": torch.quantile(tokens, 0.95).item(),
        "p99_token_error": torch.quantile(tokens, 0.99).item(),
        "worst_token_error": tokens.max().item()
    }


def save_checkpoint(name, step):
    payload = {
        "projection": "model.layers.1.mlp.down_proj.weight",
        "training_mode": "progressive_block_compensation",
        "step": step,
        "configuration": config,
        "student": student.state_dict(),
        "optimizer": optimizer.state_dict(),
        "training_state": {
            "cursor": cursor,
            "order": order.cpu(),
            "train_rng_state": rng.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all(),
            "best_error": best_error,
            "history": list(history)
        }
    }

    temporary = OUT / (name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(OUT / name)


@torch.no_grad()
def validate(step):
    global best_error

    student.eval()

    fp32 = measure(student.weight)

    quantized = grouped_quantize(
        student.weight.detach(), 4, 32
    )

    int4 = measure(quantized)
    del quantized

    row = {
        "step": step,
        "FP32": fp32,
        "INT4_G32": int4
    }

    history.append(row)

    print(
        f"VALIDATION step={step:4d} "
        f"FP32_block={fp32['block_error']:.6f} "
        f"INT4_block={int4['block_error']:.6f} "
        f"INT4_cosine={int4['block_cosine']:.6f} "
        f"INT4_local={int4['local_mlp_error']:.6f} "
        f"INT4_p95={int4['p95_token_error']:.6f}"
    )

    if step == 0:
        expected = prep["splits"]["validation"][
            "cumulative_baseline_error"
        ]

        delta = abs(int4["block_error"] - expected)

        print("Baseline expected:", expected)
        print("Baseline difference:", delta)

        assert delta < 1e-6

        print("PROGRESSIVE TRAINING BASELINE PASS")

        OUT.mkdir(parents=True, exist_ok=False)
        EVAL.mkdir(parents=True, exist_ok=False)

        (EVAL / "configuration.json").write_text(
            json.dumps(config, indent=2)
        )

    if int4["block_error"] < best_error:
        best_error = int4["block_error"]
        save_checkpoint("best.pt", step)
        print("Saved best INT4-selected checkpoint")

    (EVAL / "history.json").write_text(
        json.dumps(history, indent=2)
    )

    student.train()


print("=== INITIAL VALIDATION ===")
validate(0)

print("=== PROGRESSIVE TRAINING ===")

for step in range(1, STEPS + 1):
    if cursor + BATCH > len(X):
        order = torch.randperm(
            len(X), generator=rng, device=DEVICE
        )
        cursor = 0

    indices = order[cursor:cursor + BATCH]
    cursor += BATCH

    optimizer.zero_grad(set_to_none=True)

    loss = F.mse_loss(
        student(X[indices]), Y[indices]
    ) / BLOCK_ENERGY

    assert torch.isfinite(loss)

    loss.backward()

    grad = torch.nn.utils.clip_grad_norm_(
        student.parameters(), 1.0
    )

    assert torch.isfinite(grad)

    optimizer.step()

    if step == 1 or step % 10 == 0:
        print(
            f"TRAIN step={step:4d}/{STEPS} "
            f"loss={loss.item():.8f} "
            f"grad={grad.item():.6f}"
        )

    if step % 100 == 0:
        validate(step)

save_checkpoint("final.pt", STEPS)

torch.cuda.synchronize()

best = min(
    history,
    key=lambda row: row["INT4_G32"]["block_error"]
)

initial_error = history[0]["INT4_G32"]["block_error"]

summary = {
    "initial": history[0],
    "best": best,
    "final": history[-1],
    "relative_improvement_percent":
        100 * (1 - best_error / initial_error),
    "elapsed_seconds": time.perf_counter() - start,
    "peak_vram_mib":
        torch.cuda.max_memory_allocated() / 2**20
}

(EVAL / "summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("=== PROGRESSIVE TRAINING SUMMARY ===")
print(json.dumps(summary, indent=2))
print("Remaining disk GiB:",
      shutil.disk_usage(".").free / 2**30)
print("PROGRESSIVE DOWN TRAINING COMPLETE")
