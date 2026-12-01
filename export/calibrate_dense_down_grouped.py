import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False

SEED = 2036
BATCH = 128

OUT = Path("models/dense_down_grouped_v1")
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

print("Loading activation dataset")

data = torch.load(
    "training/activations/swiglu_joint_v1/train.pt",
    map_location="cpu",
    weights_only=True,
    mmap=True
)

# Same samples as SmoothQuant for direct comparison.
rng = np.random.default_rng(SEED)

indices = rng.choice(
    len(data["student_hidden"]),
    size=4096,
    replace=False
)

x = data["student_hidden"][indices].float().cuda()
teacher = data["teacher_output"][indices].float().cuda()

del data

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


def qdq(t, scale):
    return (
        torch.round(t / scale)
        .clamp(-128, 127)
        * scale
    )


def quantize_weights(w):

    scale = (
        w.abs().amax(dim=1, keepdim=True)
        .clamp_min(1e-8) / 127
    )

    return (
        torch.round(w / scale)
        .clamp(-127, 127)
        * scale
    )


print("Computing FP32 references")

ys = matmul(xs, W)
yv = matmul(xv, W)

print("Search FP32:", metrics(ys, ts))
print("Verify FP32:", metrics(yv, tv))

amax = stats.abs().amax(dim=0).clamp_min(1e-8)
rms = stats.square().mean(dim=0).sqrt()

orders = {
    "original": torch.arange(
        W.shape[1], device="cuda"
    ),
    "max_abs": torch.argsort(amax),
    "rms": torch.argsort(rms)
}

multipliers = [
    0.2, 0.3, 0.4, 0.55,
    0.7, 0.85, 1.0, 1.15
]

records = []
best = None
best_error = float("inf")


@torch.inference_mode()
def calibrate_group(idx):

    wg = W[:, idx].contiguous()
    xg = xs[:, idx].contiguous()
    sg = stats[:, idx].contiguous()

    reference = matmul(xg, wg)
    wq = quantize_weights(wg)

    si0 = max(
        sg.abs().max().item() / 127,
        1e-8
    )

    so0 = max(
        reference.abs().max().item() / 127,
        1e-8
    )

    si = si0
    so = so0

    def simulate(si, so):
        return qdq(
            matmul(qdq(xg, si), wq),
            so
        )

    local_error = error(
        simulate(si, so),
        reference
    )

    for sweep in range(2):

        anchor = si

        for m in multipliers:

            candidate = anchor * m

            e = error(
                simulate(candidate, so),
                reference
            )

            if e < local_error:
                si = candidate
                local_error = e

        anchor = so

        for m in multipliers:

            candidate = anchor * m

            e = error(
                simulate(si, candidate),
                reference
            )

            if e < local_error:
                so = candidate
                local_error = e

    pred = simulate(si, so)

    info = {
        "channels": int(idx.numel()),
        "input_scale": si,
        "output_scale": so,
        "input_zp": 128,
        "output_zp": 128,
        "activation_max": sg.abs().max().item(),
        "zero_fraction": (
            qdq(xg, si) == 0
        ).float().mean().item(),
        "local_error": local_error
    }

    return pred, reference, info


print("\n=== GROUPED QUANTIZATION SWEEP ===")

for order_name, order in orders.items():

    for groups in [1, 2, 4, 8, 16, 32]:

        if groups == 1 and order_name != "original":
            continue

        assert W.shape[1] % groups == 0

        chunks = order.chunk(groups)

        prediction = torch.zeros_like(ys)
        fp32_sum = torch.zeros_like(ys)

        group_info = []

        for idx in chunks:

            pred, ref, info = calibrate_group(idx)

            prediction += pred
            fp32_sum += ref

            group_info.append(info)

        equivalence_error = error(fp32_sum, ys)

        assert equivalence_error < 1e-4

        e = error(prediction, ys)

        record = {
            "ordering": order_name,
            "groups": groups,
            "channels_per_group":
                W.shape[1] // groups,
            "search_error": e,
            "search_cosine": F.cosine_similarity(
                prediction, ys, dim=1
            ).mean().item(),
            "equivalence_error": equivalence_error,
            "mean_zero_fraction": float(np.mean([
                g["zero_fraction"]
                for g in group_info
            ])),
            "weight_payload_mib":
                W.numel() / 2**20,
            "group_parameters": group_info
        }

        records.append(record)

        print(json.dumps({
            k: v for k, v in record.items()
            if k != "group_parameters"
        }))

        if e < best_error:
            best_error = e
            best = record.copy()

print("\n=== BEST CONFIGURATION ===")

print(json.dumps(best, indent=2))

# Verify only after selecting the configuration.
order = orders[best["ordering"]]

chunks = order.chunk(best["groups"])

prediction = torch.zeros_like(yv)

for idx, info in zip(
    chunks, best["group_parameters"]
):

    wg = W[:, idx].contiguous()
    wq = quantize_weights(wg)

    xg = xv[:, idx].contiguous()

    prediction += qdq(
        matmul(
            qdq(xg, info["input_scale"]),
            wq
        ),
        info["output_scale"]
    )

verification = {
    "fp32_vs_teacher": metrics(yv, tv),
    "quantized_vs_student": metrics(
        prediction, yv
    ),
    "quantized_vs_teacher": metrics(
        prediction, tv
    )
}

print("\n=== VERIFICATION ===")
print(json.dumps(verification, indent=2))

np.save(
    OUT / "channel_order.npy",
    order.cpu().numpy()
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

(OUT / "grouped_results.json").write_text(
    json.dumps(results, indent=2)
)

print("\n=== SUMMARY ===")

print("Best ordering:", best["ordering"])
print("Best groups:", best["groups"])
print("Search error:", best_error)
print("Verification:", verification)
print("Seconds:", results["seconds"])
print("Peak GPU MiB:", results["peak_gpu_mib"])

print("\nGROUPED QUANTIZATION COMPLETE")
