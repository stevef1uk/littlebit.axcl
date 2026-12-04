import argparse
import shutil
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

parser = argparse.ArgumentParser()

parser.add_argument(
    "--layer", type=int, required=True
)

parser.add_argument(
    "--steps", type=int, default=1000
)

args = parser.parse_args()

LAYER = args.layer

assert 0 <= LAYER < 48
assert args.steps > 0
assert args.steps % 100 == 0

# Configuration
DEVICE = "cuda"
SEED = 42
BITS = 32.0
ITQ_ITERATIONS = 0
STEPS = args.steps
BATCH_SIZE = 64
LR = 1e-4
VALIDATE_EVERY = 100

ROOT = Path(
    "/workspace/checkpoints/"
    "Qwen2.5-Coder-14B-Instruct"
)

OUT = Path(
    f"training/checkpoints/layer_{LAYER:02d}/"
    "down_proj_dense_v1"
)

EVAL = Path(
    f"training/evaluation/layer_{LAYER:02d}/"
    "down_proj_dense_v1"
)

DATA = Path(
    f"training/activations/layer_{LAYER:02d}/"
    "swiglu_residual_fp32_v1"
)

assert not OUT.exists(), OUT
assert not EVAL.exists(), EVAL

preparation_path = DATA / "preparation_results.json"

preparation = json.loads(
    preparation_path.read_text()
)

assert preparation["layer"] == LAYER
assert preparation["passes"] == [2, 1]

calibration_path = Path(
    preparation["calibration_source"]
)

assert hashlib.sha256(
    calibration_path.read_bytes()
).hexdigest() == preparation["calibration_sha256"]

assert preparation["splits"]["train"]["samples"] == 32768
assert preparation["splits"]["validation"]["samples"] == 4096

free_gib = shutil.disk_usage(".").free / 2**30

print("Available disk GiB:", free_gib)

if free_gib < 10:
    raise RuntimeError("Insufficient disk headroom")

OUT.mkdir(parents=True, exist_ok=False)
EVAL.mkdir(parents=True, exist_ok=False)

configuration = {
    "layer": LAYER,
    "steps": STEPS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LR,
    "seed": SEED,
    "activation_dataset": str(DATA),
    "preparation_sha256": hashlib.sha256(
        preparation_path.read_bytes()
    ).hexdigest(),
    "preparation": preparation
}

with (EVAL / "configuration.json").open("x") as f:
    json.dump(configuration, f, indent=2)

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cuda.matmul.allow_tf32 = False

# Load original teacher projection
key = f"model.layers.{LAYER}.mlp.down_proj.weight"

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

print("=== DENSE DOWN PROJECTION COMPENSATION ===")
print("GPU:", torch.cuda.get_device_name(0))
print("Projection:", key)
print("Shape:", tuple(W.shape))
print("Target bits:", BITS)
print("ITQ iterations:", ITQ_ITERATIONS)
print("Training steps:", STEPS)


# Dense compensating control.
student = nn.Linear(
    a, b, bias=False, device=DEVICE
)

with torch.no_grad():
    student.weight.copy_(W)

print("Dense FP32 down projection")
print("No binary decomposition or Joint-ITQ")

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


# Aligned teacher and hardware-simulated activations.


MODE = "dense_compensating"

train_data = torch.load(
    DATA / "train.pt",
    map_location="cpu",
    weights_only=True
)

x_train = train_data["student_hidden"].to(DEVICE)

y_train = train_data["teacher_output"].to(DEVICE)

del train_data

val_data = torch.load(
    DATA / "validation.pt",
    map_location="cpu",
    weights_only=True
)

# Both experiments use identical deployment validation.
x_val = val_data["student_hidden"].to(DEVICE)

x_val_teacher = val_data["teacher_hidden"].to(DEVICE)

y_val = val_data["teacher_output"].to(DEVICE)

del val_data

assert (b, a) == (5120, 13824)

assert x_train.shape == (32768, 13824)
assert y_train.shape == (32768, 5120)

assert x_val.shape == (4096, 13824)
assert x_val_teacher.shape == (4096, 13824)
assert y_val.shape == (4096, 5120)

for tensor in (
    x_train, y_train, x_val,
    x_val_teacher, y_val
):
    assert torch.isfinite(tensor).all()

print("Training mode:", MODE)
print("Training input:", "student_hidden")
print("Training activations:", tuple(x_train.shape))
print("Training targets:", tuple(y_train.shape))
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
def evaluate_inputs(inputs):

    squared_error = 0.0
    teacher_energy = 0.0
    cosine_sum = 0.0
    count = 0

    for offset in range(0, len(inputs), BATCH_SIZE):

        xb = inputs[offset:offset+BATCH_SIZE]

        target = y_val[offset:offset+BATCH_SIZE]

        pred = student(xb).float()

        assert torch.isfinite(pred).all()

        diff = pred - target

        squared_error += diff.square().sum().item()

        teacher_energy += target.square().sum().item()

        cosine_sum += F.cosine_similarity(
            pred, target, dim=-1
        ).sum().item()

        count += len(xb)

    return {
        "relative_error":
            (squared_error / teacher_energy) ** 0.5,

        "normalized_mse":
            squared_error / teacher_energy,

        "cosine":
            cosine_sum / count,

        "rmse":
            (squared_error / (count * b)) ** 0.5
    }


@torch.no_grad()
def validate(step):

    student.eval()

    deployed = evaluate_inputs(x_val)

    teacher_input = evaluate_inputs(x_val_teacher)

    result = {
        "step": step,
        **deployed,
        "teacher_input_error":
            teacher_input["relative_error"],

        "teacher_input_cosine":
            teacher_input["cosine"],

        "peak_vram_mib":
            torch.cuda.max_memory_allocated() / 2**20
    }

    print(
        f"VALIDATION step={step:4d} "
        f"deployed_error={result['relative_error']:.6f} "
        f"teacher_input_error={result['teacher_input_error']:.6f} "
        f"cosine={result['cosine']:.6f} "
        f"VRAM={result['peak_vram_mib']:.1f} MiB",
        flush=True
    )

    student.train()

    return result


def save_checkpoint(filename, step):
    torch.save({
        "projection": key,
        "training_mode": MODE,
        "activation_dataset": str(DATA),
        "configuration": configuration,
        "shape": (b, a),
        "bits": BITS,
        "itq_iterations": ITQ_ITERATIONS,
        "step": step,
        "student": student.state_dict(),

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
    }, OUT / (filename + ".tmp"))

    (OUT / (filename + ".tmp")).replace(
        OUT / filename
    )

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

expected = preparation[
    "splits"
]["validation"]["mlp_error_with_original_down"]

actual = history[0]["relative_error"]

print(
    f"BASELINE CHECK: actual={actual:.9f} "
    f"expected={expected:.9f} "
    f"delta={abs(actual-expected):.3e}"
)

assert abs(actual - expected) < 1e-6

print("DENSE BASELINE REPRODUCTION PASS")

torch.cuda.reset_peak_memory_stats()

print("\nStarting dense compensation training...")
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

    target = y_train[indices]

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
