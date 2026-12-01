import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False

DEVICE = "cuda"
BATCH = 128
SEED = 2036

OUT = Path("models/dense_down_smoothquant_v1")
OUT.mkdir(parents=True, exist_ok=True)

start = time.perf_counter()

print("Loading compensated weights")

ckpt = torch.load(
    "training/checkpoints/"
    "down_proj_14b_dense_compensating_best.pt",
    map_location="cpu",
    weights_only=True
)

W = ckpt["student"]["weight"].float().cuda()

del ckpt

assert W.shape == (5120, 13824)

print("Loading real SwiGLU activations")

data = torch.load(
    "training/activations/swiglu_joint_v1/train.pt",
    map_location="cpu",
    weights_only=True,
    mmap=True
)

rng = np.random.default_rng(SEED)

indices = rng.choice(
    len(data["student_hidden"]),
    size=4096,
    replace=False
)

x = data["student_hidden"][indices].float().cuda()
teacher = data["teacher_output"][indices].float().cuda()

del data

# Disjoint statistics, search and verification samples.
stats = x[:2048]

xs = x[2048:3072]
xv = x[3072:4096]

ts = teacher[2048:3072]
tv = teacher[3072:4096]


@torch.inference_mode()
def matmul(x, w):
    return torch.cat([
        xb @ w.T
        for xb in x.split(BATCH)
    ])


def error(y, ref):
    return (
        torch.linalg.vector_norm(y - ref)
        / torch.linalg.vector_norm(ref)
    ).item()


def metrics(y, ref):
    return {
        "relative_error": error(y, ref),
        "mean_cosine": F.cosine_similarity(
            y, ref, dim=1
        ).mean().item()
    }


def qdq(t, scale, zp=128):
    q = torch.clamp(
        torch.round(t / scale) + zp,
        0, 255
    )
    return (q - zp) * scale


def quantize_weights(w):

    scale = (
        w.abs().amax(dim=1, keepdim=True)
        .clamp_min(1e-8) / 127
    )

    q = torch.clamp(
        torch.round(w / scale),
        -127, 127
    )

    return q * scale


@torch.inference_mode()
def simulate(x, w, si, so):

    y = matmul(qdq(x, si), w)

    return qdq(y, so)


print("Computing FP32 references")

ys = matmul(xs, W)
yv = matmul(xv, W)

print("Search FP32:", metrics(ys, ts))
print("Verify FP32:", metrics(yv, tv))

amax = stats.abs().amax(dim=0).clamp_min(1e-6)
wmax = W.abs().amax(dim=0).clamp_min(1e-6)

print("\n=== CHANNEL STATISTICS ===")

for name, t in [
    ("Activation maxima", amax),
    ("Weight maxima", wmax)
]:
    a = t.cpu().numpy()

    print(name)

    for p in [0, 50, 90, 99, 100]:
        print(p, np.percentile(a, p))


alphas = [
    0.0, 0.25, 0.4, 0.5,
    0.6, 0.7, 0.8, 0.9, 1.0
]

multipliers = [
    0.2, 0.3, 0.4, 0.55,
    0.7, 0.85, 1.0, 1.15
]

best_error = float("inf")
best = None
best_s = None
records = []

print("\n=== SMOOTHQUANT SWEEP ===")

for alpha in alphas:

    s = (
        amax.pow(alpha)
        / wmax.pow(1.0 - alpha)
    ).clamp(1e-4, 1e4)

    # Global normalization does not change
    # the mathematical projection.
    s = s / s.median()

    ws = W * s.unsqueeze(0)

    xss = xs / s
    xvv = xv / s

    equivalent = matmul(xss, ws)

    equivalence_error = error(equivalent, ys)

    assert equivalence_error < 1e-4

    wq = quantize_weights(ws)

    # Separate statistics subset sets initial ranges.
    si0 = (
        (stats / s).abs().max().item()
        / 127
    )

    so0 = ys.abs().max().item() / 127

    si = si0
    so = so0

    local_error = error(
        simulate(xss, wq, si, so),
        ys
    )

    for sweep in range(2):

        anchor = si

        for m in multipliers:

            candidate = anchor * m

            e = error(
                simulate(xss, wq, candidate, so),
                ys
            )

            if e < local_error:
                local_error = e
                si = candidate

        anchor = so

        for m in multipliers:

            candidate = anchor * m

            e = error(
                simulate(xss, wq, si, candidate),
                ys
            )

            if e < local_error:
                local_error = e
                so = candidate

    record = {
        "alpha": alpha,
        "input_scale": si,
        "output_scale": so,
        "input_zp": 128,
        "output_zp": 128,
        "search_error": local_error,
        "equivalence_error": equivalence_error,
        "scale_min": s.min().item(),
        "scale_max": s.max().item(),
        "input_zero_fraction": (
            qdq(xss, si) == 0
        ).float().mean().item(),
        "weight_only_error": error(
            matmul(xss, wq), ys
        )
    }

    records.append(record)

    print(json.dumps(record))

    if local_error < best_error:

        best_error = local_error
        best = record.copy()
        best_s = s.clone()

    del ws, wq, xss, xvv, equivalent

print("\n=== BEST CONFIGURATION ===")
print(json.dumps(best, indent=2))

# Verification is performed only after selection.
ws = W * best_s.unsqueeze(0)
wq = quantize_weights(ws)

pred = simulate(
    xv / best_s,
    wq,
    best["input_scale"],
    best["output_scale"]
)

verification = {
    "fp32_vs_teacher": metrics(yv, tv),
    "quantized_vs_student": metrics(pred, yv),
    "quantized_vs_teacher": metrics(pred, tv)
}

print("\n=== VERIFICATION ===")
print(json.dumps(verification, indent=2))

np.save(
    OUT / "channel_scales.npy",
    best_s.cpu().numpy()
)

results = {
    "seed": SEED,
    "statistics_samples": 2048,
    "search_samples": 1024,
    "verification_samples": 1024,
    "best": best,
    "verification": verification,
    "sweep": records,
    "seconds": time.perf_counter() - start,
    "peak_gpu_mib":
        torch.cuda.max_memory_allocated() / 2**20
}

(OUT / "smoothquant_results.json").write_text(
    json.dumps(results, indent=2)
)

print("\n=== FINAL RESULTS ===")
print(json.dumps(results, indent=2))

print("\nSMOOTHQUANT CALIBRATION COMPLETE")
