import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import onnx
from onnx import numpy_helper, helper

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False

SEED = 2036
BATCH = 128

OUT = Path("models/dense_down_residual_v2")
OUT.mkdir(parents=True, exist_ok=True)

start = time.perf_counter()

print("Loading compiler quantization graph")

model = onnx.load(
    "compiled/dense_down_int8/quant/quant_axmodel.onnx"
)

fc = next(
    n for n in model.graph.node
    if n.op_type == "AxQuantizedFullyConnected"
)

attrs = {
    a.name: helper.get_attribute_value(a)
    for a in fc.attribute
}

initializers = {
    t.name: t for t in model.graph.initializer
}

qw = numpy_helper.to_array(
    initializers[fc.input[1]]
).copy()

assert qw.shape == (5120, 13824)
assert qw.dtype == np.int8

ws = np.asarray(
    attrs["weight_scales"],
    dtype=np.float32
)

assert ws.size == 5120

Wq = torch.from_numpy(qw).float().cuda()
Wq *= torch.from_numpy(ws).cuda().reshape(-1, 1)

del qw

SI = float(attrs["input_scales"][0])
ZI = int(attrs["input_zeropoints"][0])

SO = float(attrs["output_scales"][0])
ZO = int(attrs["output_zeropoints"][0])

print("Input scale:", SI, "zero point:", ZI)
print("Output scale:", SO, "zero point:", ZO)

print("Loading compensated FP32 checkpoint")

ckpt = torch.load(
    "training/checkpoints/"
    "down_proj_14b_dense_compensating_best.pt",
    map_location="cpu",
    weights_only=True
)

W = ckpt["student"]["weight"].float().cuda()

del ckpt

print("Loading activation dataset")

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

xs = x[2048:3072]
xv = x[3072:4096]

ts = teacher[2048:3072]
tv = teacher[3072:4096]


@torch.inference_mode()
def matmul(x, w):
    return torch.cat([
        xb @ w.T for xb in x.split(BATCH)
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


def qdq(t, scale, zp):
    return (
        torch.clamp(
            torch.round(t / scale) + zp,
            0, 255
        ) - zp
    ) * scale


print("Computing FP32 references")

ys = matmul(xs, W)
yv = matmul(xv, W)

print("FP32 vs teacher:", metrics(yv, tv))
print("Weight-only error:", metrics(matmul(xv, Wq), yv))

del W


@torch.inference_mode()
def residual_simulate(x, passes, headroom):

    residual = x.clone()

    output = torch.zeros(
        (x.shape[0], Wq.shape[0]),
        dtype=torch.float32,
        device=x.device
    )

    details = []

    for p in range(passes):

        pos = residual.amax(
            dim=1, keepdim=True
        ).clamp_min(0)

        neg = (-residual).amax(
            dim=1, keepdim=True
        ).clamp_min(0)

        scale = torch.maximum(
            pos / ((255 - ZI) * SI),
            neg / (ZI * SI)
        ).clamp_min(1e-8)

        scale *= headroom[p]

        quantized = qdq(
            residual / scale, SI, ZI
        )

        component = quantized * scale

        raw_output = matmul(quantized, Wq)

        qoutput = qdq(raw_output, SO, ZO)

        output += qoutput * scale

        residual -= component

        clipped = (
            (raw_output < -ZO * SO)
            | (raw_output > (255 - ZO) * SO)
        ).float().mean().item()

        details.append({
            "pass": p + 1,
            "remaining_input_error": (torch.linalg.vector_norm(residual) / torch.linalg.vector_norm(x)).item(),
            "output_clipped_fraction": clipped,
            "scale_min": scale.min().item(),
            "scale_max": scale.max().item()
        })

    return output, details


print("\n=== BASELINE ===")

yb = qdq(
    matmul(qdq(xv, SI, ZI), Wq),
    SO, ZO
)

baseline = {
    "vs_student": metrics(yb, yv),
    "vs_teacher": metrics(yb, tv)
}

print(json.dumps(baseline, indent=2))


from itertools import product

records = []

best_error = float("inf")
best = None

print("\n=== INDEPENDENT HEADROOM SWEEP ===")

for h1, h2 in product(
    [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0],
    [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
):

    headroom = [h1, h2]

    pred, details = residual_simulate(
        xs, 2, headroom
    )

    e = error(pred, ys)

    record = {
        "passes": 2,
        "headroom": headroom,
        "search_error": e,
        "details": details
    }

    records.append(record)

    if e < best_error:

        best_error = e
        best = record.copy()

        print(
            "Improved:",
            headroom,
            "error:", e,
            "residual:", details[-1][
                "remaining_input_error"
            ],
            "clipped:", details[-1][
                "output_clipped_fraction"
            ]
        )

print("\n=== BEST TWO-PASS CONFIGURATION ===")
print(json.dumps(best, indent=2))

best2 = best.copy()

print("\n=== THREE-PASS REFINEMENT ===")

best3 = None
best3_error = float("inf")

for h3 in [1, 2, 4, 8, 12, 16, 24, 32, 48, 64]:

    headroom = best2["headroom"] + [h3]

    pred, details = residual_simulate(
        xs, 3, headroom
    )

    e = error(pred, ys)

    record = {
        "passes": 3,
        "headroom": headroom,
        "search_error": e,
        "details": details
    }

    records.append(record)

    if e < best3_error:

        best3_error = e
        best3 = record.copy()

        print("Improved:", headroom, e)

print("\n=== VERIFICATION ===")

verification = []

for config in [best2, best3]:

    pred, details = residual_simulate(
        xv,
        config["passes"],
        config["headroom"]
    )

    result = {
        "passes": config["passes"],
        "headroom": config["headroom"],
        "search_error": config["search_error"],
        "vs_student": metrics(pred, yv),
        "vs_teacher": metrics(pred, tv),
        "details": details
    }

    verification.append(result)

    print(json.dumps(result, indent=2))

results = {
    "seed": SEED,
    "input_scale": SI,
    "input_zp": ZI,
    "output_scale": SO,
    "output_zp": ZO,
    "baseline": baseline,
    "verification": verification,
    "sweep": records,
    "seconds": time.perf_counter() - start,
    "peak_gpu_mib":
        torch.cuda.max_memory_allocated() / 2**20
}

(OUT / "residual_results.json").write_text(
    json.dumps(results, indent=2)
)

print("\n=== SUMMARY ===")

for r in verification:

    print(
        "Passes:", r["passes"],
        "Headroom:", r["headroom"],
        "Student error:",
        r["vs_student"]["relative_error"],
        "Teacher error:",
        r["vs_teacher"]["relative_error"],
        "Teacher cosine:",
        r["vs_teacher"]["mean_cosine"],
        "Final input residual:",
        r["details"][-1]["remaining_input_error"],
        "Final output clipping:",
        r["details"][-1]["output_clipped_fraction"]
    )

print("Seconds:", results["seconds"])
print("Peak GPU MiB:", results["peak_gpu_mib"])

print("\nRESIDUAL V2 CALIBRATION COMPLETE")
