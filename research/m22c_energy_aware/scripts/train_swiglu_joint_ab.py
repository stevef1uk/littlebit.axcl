import os
import sys
import argparse
import json
import time
from pathlib import Path

os.environ.setdefault("LOCAL_RANK", "0")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "LittleBit"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from quantization.utils import quant_util
from quantization.modules.littlebit import LittleBitLinear
from quantization.functions import STEBinary
from quantization.utils.binary_packer import binary_unpacker

parser = argparse.ArgumentParser()
parser.add_argument("--layer", type=int, required=True)
parser.add_argument("--steps", type=int, default=2000)
parser.add_argument("--batch-size", type=int, default=64)
parser.add_argument("--lr", type=float, default=1e-5)
parser.add_argument("--validate-every", type=int, default=100)
parser.add_argument("--run", required=True)
parser.add_argument("--gate-checkpoint", default=None)
parser.add_argument("--up-checkpoint", default=None)
parser.add_argument("--output-root", default=None)
parser.add_argument("--data-root", default=None)
parser.add_argument("--compact-checkpoint", action="store_true")
args = parser.parse_args()

assert 0 <= args.layer < 48
assert args.steps > 0
assert args.batch_size > 0
assert args.lr > 0
assert args.validate_every > 0
assert args.steps % args.validate_every == 0
assert args.run.isidentifier()

DEVICE = "cuda"
SEED = 42
L = args.layer
BATCH = args.batch_size

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cuda.matmul.allow_tf32 = False

ROOT = Path("checkpoints/Qwen2.5-Coder-14B-Instruct")
BASE = Path(f"training/checkpoints/layer_{L:02d}")
DATA = (
    Path(args.data_root)
    if args.data_root
    else Path(f"training/activations/layer_{L:02d}/real_coding_v1")
)

if args.output_root:
    OUTPUT_ROOT = Path(args.output_root)
    OUT = OUTPUT_ROOT / "checkpoint"
    EVAL = OUTPUT_ROOT / "evaluation"
else:
    OUT = BASE / f"swiglu_joint_{args.run}"
    EVAL = Path(
        f"training/evaluation/layer_{L:02d}/"
        f"swiglu_joint_{args.run}"
    )

if OUT.exists() or EVAL.exists():
    raise FileExistsError("Experiment already exists")

index = json.loads(
    (ROOT / "model.safetensors.index.json").read_text()
)["weight_map"]


def teacher_weight(branch):
    key = f"model.layers.{L}.mlp.{branch}_proj.weight"

    with safe_open(
        str(ROOT / index[key]),
        framework="pt",
        device="cpu"
    ) as f:
        return f.get_tensor(key).to(
            DEVICE, dtype=torch.float32
        )


def restore_projection(branch):
    configured = (
        args.gate_checkpoint if branch == "gate"
        else args.up_checkpoint
    )
    path = (
        Path(configured)
        if configured
        else BASE / f"{branch}_proj/best.pt"
    )

    ck = torch.load(
        path, map_location="cpu", weights_only=True
    )

    full_training_schema = (
        ck.get("schema") in (
            "m22d_energy_aware_training_state_v2",
            "m22g_gate_training_state_v1",
        )
    )
    m22j_schema = ck.get("schema") == "m22j_binary_init_training_state_v1"
    m22k_schema = ck.get("schema") == "m22k_ste_diagnostic_state_v1"
    legacy_schema = (
        "latent_parameters" in ck
        and not full_training_schema
        and not m22j_schema
        and not m22k_schema
    )
    if full_training_schema or m22j_schema or m22k_schema:
        latent = ck["latent_parameters"]
        b, a = 13824, 5120
        state = ck["student"]
    elif legacy_schema:
        latent = ck["latent_parameters"]
        b, a = ck["shape"]
        state = ck["student"]
    else:
        latent = ck["student"]
        b, a = 13824, 5120
        state = ck["student"]
    rank = latent["v1"].numel()

    assert rank == 3712

    student = nn.Linear(
        a, b, bias=False, device="meta"
    )

    student.__class__ = LittleBitLinear

    student.__quant_convert__(
        do_train=False,
        quant_func=STEBinary,
        split_dim=rank,
        eff_bit=None,
        residual=False,
        use_itq=False
    )

    student.do_train = True
    student._binarized = False

    student = student.to_empty(device=DEVICE)
    if legacy_schema:
        student.load_state_dict(state, strict=True)
    else:
        for name in ("U", "V", "u1", "u2", "v1", "v2"):
            if name not in latent:
                continue
            setattr(student, name, nn.Parameter(
                latent[name].to(DEVICE, dtype=torch.float32)
            ))
        if not full_training_schema and not m22j_schema and not m22k_schema:
            for name in ("U", "V"):
                shape = tuple(state[f"{name}_shape"].tolist())
                unpacked = binary_unpacker(
                    state[f"{name}_packed"].to(DEVICE), shape
                ).to(torch.float32)
                setattr(student, name, nn.Parameter(unpacked))
        for name in ("_eff_bit_target", "_split_dim_final",
                     "_eff_bit_actual"):
            setattr(student, name, state[name].to(DEVICE))
        student.do_train = True
        student._binarized = False

    print(
        f"RESTORE PASS: {branch}, "
        f"step={ck.get('step', 'best')}, rank={rank}",
        flush=True
    )

    return student


print("=== JOINT SWIGLU QAT ===")
print("GPU:", torch.cuda.get_device_name(0))
print("Layer:", L)
print("Run:", args.run)

gate = restore_projection("gate")
up = restore_projection("up")

WG = teacher_weight("gate")
WU = teacher_weight("up")
WD = teacher_weight("down")

params = list(gate.parameters()) + list(up.parameters())

print(
    "Trainable parameters:",
    sum(p.numel() for p in params)
)

optimizer = torch.optim.AdamW(
    params,
    lr=args.lr,
    weight_decay=0.0
)

x_train = torch.load(
    DATA / "train.pt", weights_only=True
).to(DEVICE)

x_val = torch.load(
    DATA / "validation.pt", weights_only=True
).to(DEVICE)

assert x_train.shape == (32768, 5120)
assert x_val.shape == (4096, 5120)
assert torch.isfinite(x_train).all()
assert torch.isfinite(x_val).all()

rng = torch.Generator(device=DEVICE)
rng.manual_seed(12345)

order = torch.randperm(
    len(x_train), generator=rng, device=DEVICE
)

cursor = 0
history = []
best_error = float("inf")


@torch.no_grad()
def targets(x):
    g = x @ WG.T
    u = x @ WU.T
    h = F.silu(g) * u
    return g, u, h


def nmse(pred, target):
    return (
        F.mse_loss(pred, target)
        / target.square().mean().clamp_min(1e-12)
    )


@torch.no_grad()
def validate(step):
    gate.eval()
    up.eval()

    names = ("gate", "up", "swiglu", "mlp")
    errors = dict.fromkeys(names, 0.0)
    energies = dict.fromkeys(names, 0.0)
    cosines = dict.fromkeys(names, 0.0)

    count = 0

    for x in x_val.split(BATCH):
        tg, tu, th = targets(x)

        pg = gate(x)
        pu = up(x)
        ph = F.silu(pg) * pu

        ty = th @ WD.T
        py = ph @ WD.T

        pairs = {
            "gate": (pg, tg),
            "up": (pu, tu),
            "swiglu": (ph, th),
            "mlp": (py, ty)
        }

        for name, (pred, target) in pairs.items():
            assert torch.isfinite(pred).all()

            errors[name] += (
                (pred - target).square().sum().item()
            )

            energies[name] += (
                target.square().sum().item()
            )

            cosines[name] += F.cosine_similarity(
                pred, target, dim=-1
            ).sum().item()

        count += len(x)

    result = {"step": step}

    for name in names:
        result[name] = {
            "relative_error": (
                errors[name] / max(energies[name], 1e-30)
            ) ** 0.5,
            "cosine": cosines[name] / count
        }

    result["peak_vram_mib"] = (
        torch.cuda.max_memory_allocated() / 2**20
    )

    print(
        f"VALIDATION step={step:4d} "
        + " ".join(
            f"{name}={result[name]['relative_error']:.6f}"
            for name in names
        )
        + f" VRAM={result['peak_vram_mib']:.1f} MiB",
        flush=True
    )

    gate.train()
    up.train()

    return result


def save_checkpoint(filename, step):
    branches = {}

    for name, student in (("gate", gate), ("up", up)):
        branches[name] = {
            "projection": (
                f"model.layers.{L}.mlp.{name}_proj.weight"
            ),
            "shape": (13824, 5120),
            "bits": 1.0,
            "step": step,
            "student": {
                k: v.detach().cpu()
                for k, v in student.state_dict().items()
            },
            "latent_parameters": {
                k: v.detach().cpu().clone()
                for k, v in student.named_parameters()
            }
        }

    payload = {
        "layer": L,
        "step": step,
        "configuration": vars(args),
        "branches": branches,
    }
    if not args.compact_checkpoint:
        payload["optimizer"] = optimizer.state_dict()
        payload["training_state"] = {
            "cursor": cursor,
            "order": order.cpu(),
            "train_rng_state": rng.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all(),
            "best_error": best_error,
            "history": list(history)
        }
    torch.save(payload, OUT / filename)


def record_validation(step):
    global best_error

    result = validate(step)
    history.append(result)

    error = result["swiglu"]["relative_error"]

    if error < best_error:
        best_error = error
        save_checkpoint("best.pt", step)
        print("Saved best joint checkpoint", flush=True)

    (EVAL / "history.json").write_text(
        json.dumps(history, indent=2)
    )


OUT.mkdir(parents=True, exist_ok=False)
EVAL.mkdir(parents=True, exist_ok=False)

(EVAL / "configuration.json").write_text(
    json.dumps({
        **vars(args),
        "seed": SEED,
        "gate_auxiliary_weight": 0.01,
        "up_auxiliary_weight": 0.01,
        "activation_quantisation": False
    }, indent=2)
)

# Measure baseline before any parameter updates.
record_validation(0)

torch.cuda.reset_peak_memory_stats()
start = time.perf_counter()

for step in range(1, args.steps + 1):

    if cursor + BATCH > len(x_train):
        order = torch.randperm(
            len(x_train),
            generator=rng,
            device=DEVICE
        )
        cursor = 0

    x = x_train[order[cursor:cursor+BATCH]]
    cursor += BATCH

    tg, tu, th = targets(x)

    optimizer.zero_grad(set_to_none=True)

    pg = gate(x)
    pu = up(x)
    ph = F.silu(pg) * pu

    loss_h = nmse(ph, th)
    loss_g = nmse(pg, tg)
    loss_u = nmse(pu, tu)

    loss = (
        loss_h
        + 0.01 * loss_g
        + 0.01 * loss_u
    )

    assert torch.isfinite(loss)

    loss.backward()

    if step == 1:
        print("\n=== GRADIENT VERIFICATION ===")

        for branch, student in (
            ("gate", gate), ("up", up)
        ):
            for name, p in student.named_parameters():
                assert p.grad is not None
                assert torch.isfinite(p.grad).all()

                norm = p.grad.norm().item()
                assert norm > 0.0

                print(
                    branch, name,
                    "gradient norm:", norm
                )

        print("GRADIENT VERIFICATION PASS\n")

    grad_norm = torch.nn.utils.clip_grad_norm_(
        params, max_norm=1.0
    )

    assert torch.isfinite(grad_norm)

    optimizer.step()

    if step == 1 or step % 10 == 0:
        print(
            f"TRAIN step={step:4d}/{args.steps} "
            f"loss={loss.item():.6f} "
            f"swiglu={loss_h.item():.6f} "
            f"gate={loss_g.item():.6f} "
            f"up={loss_u.item():.6f} "
            f"grad={grad_norm.item():.6f}",
            flush=True
        )

    if step % args.validate_every == 0:
        record_validation(step)

torch.cuda.synchronize()

save_checkpoint("final.pt", args.steps)

print("\n=== JOINT QAT COMPLETE ===")
print("Elapsed seconds:", time.perf_counter() - start)
print("Initial:", json.dumps(history[0], indent=2))
print("Final:", json.dumps(history[-1], indent=2))
print("Best SwiGLU error:", best_error)
print("Checkpoints:", OUT)
