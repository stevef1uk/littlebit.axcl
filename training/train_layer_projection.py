import os
import argparse
import sys
import json
import time
from pathlib import Path

os.environ.setdefault("LOCAL_RANK", "0")
sys.path.insert(0, "/workspace/LittleBit")

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from quantization.utils import quant_util
from quantization.modules.littlebit import LittleBitLinear
from quantization.functions import STEBinary

# Configurable layer-specific training
parser = argparse.ArgumentParser()

parser.add_argument("--layer", type=int, required=True)

parser.add_argument(
    "--projection",
    choices=["gate", "up"],
    required=True
)

parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--bits", type=float, default=1.0)
parser.add_argument("--itq-iterations", type=int, default=10)
parser.add_argument("--batch-size", type=int, default=64)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--validate-every", type=int, default=100)

args = parser.parse_args()

assert 0 <= args.layer < 48
assert args.steps > 0
assert args.validate_every > 0
assert args.steps % args.validate_every == 0
assert args.batch_size > 0
assert args.bits > 0
assert args.itq_iterations > 0
assert args.lr > 0

PROJECTION = args.projection + "_proj"

# Configuration
DEVICE = "cuda"
SEED = 42
BITS = args.bits
ITQ_ITERATIONS = args.itq_iterations
STEPS = args.steps
BATCH_SIZE = args.batch_size
LR = args.lr
VALIDATE_EVERY = args.validate_every

ROOT = Path(
    "/workspace/checkpoints/"
    "Qwen2.5-Coder-14B-Instruct"
)

OUT = Path(
    f"/workspace/training/checkpoints/"
    f"layer_{args.layer:02d}/{PROJECTION}"
)
EVAL = Path(
    f"/workspace/training/evaluation/"
    f"layer_{args.layer:02d}/{PROJECTION}"
)

if OUT.exists() or EVAL.exists():
    raise FileExistsError(
        "Refusing to overwrite an existing experiment"
    )

OUT.mkdir(parents=True, exist_ok=False)
EVAL.mkdir(parents=True, exist_ok=True)

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cuda.matmul.allow_tf32 = False

# Load original teacher projection
key = f"model.layers.{args.layer}.mlp.{PROJECTION}.weight"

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

W.requires_grad_(False)
b, a = W.shape

print("=== LITTLEBIT-2 14B REAL ACTIVATION QAT ===")
print("GPU:", torch.cuda.get_device_name(0))
print("Projection:", key)
print("Shape:", tuple(W.shape))
print("Target bits:", BITS)
print("ITQ iterations:", ITQ_ITERATIONS)
print("Training steps:", STEPS)

# Initialize compressed student
student = nn.Linear(
    a, b, bias=False, device=DEVICE
)

with torch.no_grad():
    student.weight.copy_(W)

student.__class__ = LittleBitLinear

print("\nInitializing Joint-ITQ...")
start = time.perf_counter()

with torch.no_grad():
    student.__quant_convert__(
        do_train=True,
        quant_func=STEBinary,
        eff_bit=BITS,
        residual=False,
        use_itq=True,
        itq_n_iter=ITQ_ITERATIONS
    )

torch.cuda.synchronize()

print("Initialization seconds:",
      time.perf_counter() - start)

print("\nTrainable parameters:")

rank = student.v1.numel()

print("Actual binary factor rank:", rank)

if BITS == 1.0:
    assert rank == 3712, f"Unexpected rank: {rank}"

(EVAL / "configuration.json").write_text(
    json.dumps({
        **vars(args),
        "projection_key": key,
        "actual_rank": rank,
        "seed": SEED,
        "shape": [b, a],
    }, indent=2)
)

params = []

for name, p in student.named_parameters():
    if p.requires_grad:
        params.append(p)
        print(name, tuple(p.shape), p.dtype)

assert params, "No trainable parameters found"

optimizer = torch.optim.AdamW(
    params,
    lr=LR,
    weight_decay=0.0
)

# Genuine pretrained coding activations
DATA = Path(
    f"/workspace/training/activations/"
    f"layer_{args.layer:02d}/real_coding_v1"
)

x_train = torch.load(
    DATA / "train.pt",
    weights_only=True
).to(DEVICE)

x_val = torch.load(
    DATA / "validation.pt",
    weights_only=True
).to(DEVICE)

assert x_train.shape == (32768, a)
assert x_val.shape == (4096, a)
assert torch.isfinite(x_train).all()
assert torch.isfinite(x_val).all()

print("Training activations:", tuple(x_train.shape))
print("Validation activations:", tuple(x_val.shape))

train_rng = torch.Generator(device=DEVICE)
train_rng.manual_seed(12345)

order = torch.randperm(
    len(x_train),
    generator=train_rng,
    device=DEVICE
)

cursor = 0

history = []
best_error = float("inf")

@torch.no_grad()
def validate(step):
    student.eval()

    squared_error = 0.0
    teacher_energy = 0.0
    cosine_sum = 0.0
    count = 0

    for xb in x_val.split(BATCH_SIZE):
        target = xb @ W.T
        pred = student(xb).float()
        diff = pred - target

        assert torch.isfinite(pred).all()

        squared_error += diff.square().sum().item()
        teacher_energy += target.square().sum().item()

        cosine_sum += F.cosine_similarity(
            pred, target, dim=-1
        ).sum().item()

        count += len(xb)

    error = (squared_error / teacher_energy) ** 0.5
    cosine = cosine_sum / count
    rmse = (squared_error / (count * b)) ** 0.5

    result = {
        "step": step,
        "relative_error": error,
        "normalized_mse": squared_error / teacher_energy,
        "cosine": cosine,
        "rmse": rmse,
        "peak_vram_mib":
            torch.cuda.max_memory_allocated() / 2**20
    }

    print(
        f"VALIDATION step={step:4d} "
        f"error={error:.6f} "
        f"cosine={cosine:.6f} "
        f"rmse={rmse:.6f} "
        f"VRAM={result['peak_vram_mib']:.1f} MiB",
        flush=True
    )

    student.train()
    return result

def save_checkpoint(filename, step):
    torch.save({
        "projection": key,
        "shape": (b, a),
        "bits": BITS,
        "itq_iterations": ITQ_ITERATIONS,
        "step": step,
        "student": student.state_dict(),

        # Preserve original latent parameters.
        "latent_parameters": {
            name: p.detach().cpu().clone()
            for name, p in student.named_parameters()
        },

        # Preserve training continuation state.
        "training_state": {
            "cursor": cursor,
            "order": order.detach().cpu(),
            "train_rng_state": train_rng.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all(),
            "best_error": best_error,
            "history": list(history),
            "learning_rate": LR,
            "batch_size": BATCH_SIZE
        },
        "optimizer": optimizer.state_dict()
    }, OUT / filename)

def record_validation(step):
    global best_error

    result = validate(step)
    history.append(result)

    if result["relative_error"] < best_error:
        best_error = result["relative_error"]

        save_checkpoint(
            "best.pt", step
        )

        print("Saved best checkpoint", flush=True)

    (EVAL / "history.json").write_text(
        json.dumps(history, indent=2)
    )

# Initial validation
student.train()
record_validation(0)

torch.cuda.reset_peak_memory_stats()

print("\nStarting QAT...")
start = time.perf_counter()

for step in range(1, STEPS + 1):

    if cursor + BATCH_SIZE > len(x_train):
        order = torch.randperm(
            len(x_train),
            generator=train_rng,
            device=DEVICE
        )
        cursor = 0

    indices = order[cursor:cursor+BATCH_SIZE]
    x = x_train[indices]
    cursor += BATCH_SIZE

    with torch.no_grad():
        target = x @ W.T

    optimizer.zero_grad(set_to_none=True)

    pred = student(x)

    loss = (
        F.mse_loss(pred.float(), target)
        / target.square().mean().clamp_min(1e-8)
    )

    if not torch.isfinite(loss):
        raise RuntimeError(
            f"Non-finite loss at step {step}"
        )

    loss.backward()

    grad_norm = torch.nn.utils.clip_grad_norm_(
        params, max_norm=1.0
    )

    if not torch.isfinite(grad_norm):
        raise RuntimeError(
            f"Non-finite gradient at step {step}"
        )

    optimizer.step()

    if step == 1 or step % 10 == 0:
        print(
            f"TRAIN step={step:4d}/{STEPS} "
            f"loss={loss.item():.6f} "
            f"grad={grad_norm.item():.6f}",
            flush=True
        )

    if step % VALIDATE_EVERY == 0:
        record_validation(step)

torch.cuda.synchronize()

save_checkpoint("final.pt", STEPS)

print("\n=== TRAINING COMPLETE ===")
print("Total seconds:", time.perf_counter() - start)
print("Initial error:", history[0]["relative_error"])
print("Final error:", history[-1]["relative_error"])
print("Best error:", best_error)
print("Initial cosine:", history[0]["cosine"])
print("Final cosine:", history[-1]["cosine"])
print("Checkpoints:", OUT)
