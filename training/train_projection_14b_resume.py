import os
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

# Configuration
DEVICE = "cuda"
SEED = 42
BITS = 1.0
ITQ_ITERATIONS = 10
STEPS = 5000
BATCH_SIZE = 64
LR = 1e-4
VALIDATE_EVERY = 100

ROOT = Path(
    "/workspace/checkpoints/"
    "Qwen2.5-Coder-14B-Instruct"
)

OUT = Path("/workspace/training/checkpoints")
EVAL = Path("/workspace/training/evaluation")

OUT.mkdir(parents=True, exist_ok=True)
EVAL.mkdir(parents=True, exist_ok=True)

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cuda.matmul.allow_tf32 = False

# Load original teacher projection
key = "model.layers.0.mlp.gate_proj.weight"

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

print("=== LITTLEBIT-2 14B CONTINUED REAL QAT ===")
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


# Restore binary factors from synthetic QAT.
print("\nRestoring synthetic-trained checkpoint")

checkpoint = torch.load(
    OUT / "gate_proj_14b_best.pt",
    map_location="cpu",
    weights_only=True
)

state = checkpoint["student"]

def unpack_factor(name):

    packed = state[name + "_packed"].to(
        DEVICE, torch.int32
    )

    rows, cols = [
        int(v)
        for v in state[name + "_shape"]
    ]

    shifts = torch.arange(
        32, device=DEVICE, dtype=torch.int32
    )

    bits = (
        (packed.unsqueeze(-1) >> shifts) & 1
    )

    bits = bits.reshape(rows, -1)[:, :cols]

    return 1.0 - 2.0 * bits.float()

with torch.no_grad():

    for name in ("U", "V"):

        restored = unpack_factor(name)
        param = getattr(student, name)

        assert restored.shape == param.shape

        param.copy_(restored)

        print("Restored", name, tuple(param.shape))

    for name in ("v1", "v2", "u1", "u2"):

        param = getattr(student, name)
        restored = state[name].to(
            DEVICE, param.dtype
        )

        assert restored.shape == param.shape

        param.copy_(restored)

        print("Restored", name, tuple(param.shape))

    # Verify restored forward against packed factors.
    probe = torch.randn(16, a, device=DEVICE)

    V = unpack_factor("V")
    U = unpack_factor("U")

    reference = (
        (
            (probe * student.v2) @ V.T
        ) * (student.v1 * student.u2)
    ) @ U.T

    reference = reference * student.u1

    actual = student(probe)

    restore_error = (
        (actual - reference).norm()
        / reference.norm().clamp_min(1e-12)
    ).item()

    print("Restore relative error:", restore_error)

    assert restore_error < 1e-5

    del U, V, probe, actual, reference, restored

del state, checkpoint

torch.cuda.empty_cache()

print("SYNTHETIC CHECKPOINT RESTORE PASS")


print("\nTrainable parameters:")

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
    "/workspace/training/activations/real_coding_v1"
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
        "optimizer": optimizer.state_dict()
    }, OUT / filename)

def record_validation(step):
    global best_error

    result = validate(step)
    history.append(result)

    if result["relative_error"] < best_error:
        best_error = result["relative_error"]

        save_checkpoint(
            "gate_proj_14b_resume_best.pt", step
        )

        print("Saved best checkpoint", flush=True)

    (EVAL / "gate_proj_14b_resume_history.json").write_text(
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

save_checkpoint("gate_proj_14b_resume_final.pt", STEPS)

print("\n=== TRAINING COMPLETE ===")
print("Total seconds:", time.perf_counter() - start)
print("Initial error:", history[0]["relative_error"])
print("Final error:", history[-1]["relative_error"])
print("Best error:", best_error)
print("Initial cosine:", history[0]["cosine"])
print("Final cosine:", history[-1]["cosine"])
print("Checkpoints:", OUT)
