import json
import time
from pathlib import Path

import numpy as np
import torch
import onnx
from onnx import numpy_helper, helper

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False

DEVICE = "cuda"
BATCH = 128

GRAPH = Path(
    "compiled/dense_down_int8/quant/quant_axmodel.onnx"
)

OUT = Path("models/dense_down_calibrated_v1")
OUT.mkdir(parents=True, exist_ok=True)

start = time.perf_counter()

print("Loading compiler quantization graph")

model = onnx.load(str(GRAPH))

nodes = {
    n.op_type: n for n in model.graph.node
}

fc = nodes["AxQuantizedFullyConnected"]

attrs = {
    a.name: helper.get_attribute_value(a)
    for a in fc.attribute
}

initializers = {
    t.name: t for t in model.graph.initializer
}

qweight = numpy_helper.to_array(
    initializers[fc.input[1]]
).copy()

assert qweight.shape == (5120, 13824)
assert qweight.dtype == np.int8

weight_scales = np.asarray(
    attrs["weight_scales"],
    dtype=np.float32
)

assert weight_scales.size == 5120

print("Weight scales:", weight_scales.shape)

W = torch.from_numpy(qweight).to(
    DEVICE, dtype=torch.float32
)

W *= torch.from_numpy(weight_scales).to(
    DEVICE
).reshape(-1, 1)

del qweight

baseline = {
    "input_scale": float(attrs["input_scales"][0]),
    "input_zp": int(attrs["input_zeropoints"][0]),
    "output_scale": float(attrs["output_scales"][0]),
    "output_zp": int(attrs["output_zeropoints"][0])
}

print("Baseline:", baseline)

ckpt = torch.load(
    "training/checkpoints/"
    "down_proj_14b_dense_compensating_best.pt",
    map_location="cpu",
    weights_only=True
)

Wfp = ckpt["student"]["weight"].float().cuda()

del ckpt

data = torch.load(
    "training/activations/swiglu_joint_v1/train.pt",
    map_location="cpu",
    weights_only=True,
    mmap=True
)

rng = np.random.default_rng(2035)

indices = rng.choice(
    len(data["student_hidden"]),
    size=2048,
    replace=False
)

x = data["student_hidden"][indices].float().cuda()

teacher = data["teacher_output"][indices].float().cuda()

del data

with torch.inference_mode():
    student = torch.cat([
        xb @ Wfp.T for xb in x.split(BATCH)
    ])

del Wfp

def qdq(t, scale, zp):

    q = torch.clamp(
        torch.round(t / scale) + zp,
        0, 255
    )

    return (q - zp) * scale


@torch.inference_mode()
def simulate(x, p):

    outputs = []

    for xb in x.split(BATCH):

        xq = qdq(
            xb,
            p["input_scale"],
            p["input_zp"]
        )

        y = xq @ W.T

        yq = qdq(
            y,
            p["output_scale"],
            p["output_zp"]
        )

        outputs.append(yq)

    return torch.cat(outputs)


def relative_error(y, ref):

    return (
        torch.linalg.vector_norm(y - ref)
        / torch.linalg.vector_norm(ref)
    ).item()


def metrics(y, ref):

    return {
        "relative_error": relative_error(y, ref),
        "mean_cosine": torch.nn.functional
            .cosine_similarity(y, ref, dim=1)
            .mean().item()
    }


def evaluate(p, subset):

    y = simulate(x[subset], p)

    return relative_error(
        y, student[subset]
    )


search = slice(0, 1024)
verify = slice(1024, 2048)

print("\n=== ACTIVATION DISTRIBUTION ===")

a = x[search].abs().cpu().numpy()

print("Input std:", x[search].std().item())

for p in [50, 90, 95, 99, 99.9, 99.99, 100]:
    print(p, np.percentile(a, p))

xq = qdq(
    x[search],
    baseline["input_scale"],
    baseline["input_zp"]
)

print(
    "Baseline input zero fraction:",
    (xq == 0).float().mean().item()
)

print(
    "Baseline input quantization error:",
    relative_error(xq, x[search])
)

del a, xq

print("\n=== BASELINE SIMULATION ===")

y0 = simulate(x[verify], baseline)

baseline_metrics = {
    "vs_student": metrics(y0, student[verify]),
    "vs_teacher": metrics(y0, teacher[verify])
}

print(json.dumps(baseline_metrics, indent=2))

best = baseline.copy()
best_error = evaluate(best, search)

print("\n=== SCALE OPTIMIZATION ===")

multipliers = [
    0.15, 0.2, 0.3, 0.4,
    0.55, 0.7, 0.85,
    1.0, 1.15, 1.3, 1.5
]

for sweep in range(3):

    for key in ["input_scale", "output_scale"]:

        anchor = best.copy()

        for multiplier in multipliers:

            candidate = anchor.copy()
            candidate[key] *= multiplier

            error = evaluate(candidate, search)

            if error < best_error:

                best_error = error
                best = candidate.copy()

                print(
                    "Improved:",
                    key,
                    best[key],
                    "error:",
                    best_error
                )

    for key in ["input_zp", "output_zp"]:

        for zp in [
            96, 112, 120, 128,
            136, 144, 160
        ]:

            candidate = best.copy()
            candidate[key] = zp

            error = evaluate(candidate, search)

            if error < best_error:

                best_error = error
                best = candidate.copy()

                print(
                    "Improved:",
                    key,
                    zp,
                    "error:",
                    best_error
                )

    print("Sweep:", sweep + 1, best_error)

print("\n=== INDEPENDENT CALIBRATION VERIFICATION ===")

y1 = simulate(x[verify], best)

optimized_metrics = {
    "vs_student": metrics(y1, student[verify]),
    "vs_teacher": metrics(y1, teacher[verify])
}

results = {
    "baseline_parameters": baseline,
    "baseline_metrics": baseline_metrics,
    "optimized_parameters": best,
    "optimized_metrics": optimized_metrics,
    "search_error": best_error,
    "search_samples": 1024,
    "verification_samples": 1024,
    "seed": 2035,
    "seconds": time.perf_counter() - start,
    "peak_gpu_mib":
        torch.cuda.max_memory_allocated() / 2**20
}

print(json.dumps(results, indent=2))

path = OUT / "calibration_results.json"

path.write_text(json.dumps(results, indent=2))

print("Saved:", path)
print("DENSE DOWN CALIBRATION COMPLETE")
