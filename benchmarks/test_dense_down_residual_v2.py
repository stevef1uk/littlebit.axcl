import json
import time
import subprocess
from pathlib import Path

import numpy as np
import axengine as axe
from runtime.dense_down_residual import ResidualDown

ROOT = Path("models/dense_down_v1")

MODEL = ROOT / "down_proj_compensated_int8.axmodel"

WARMUP = 10
TIMED_RUNS = 100


def snapshot(label):
    print(f"\n=== NPU MEMORY: {label} ===")

    subprocess.run(
        ["/usr/bin/axcl/axcl-smi"],
        check=False
    )


def compare(pred, ref):

    pred = pred.astype(np.float64)
    ref = ref.astype(np.float64)

    diff = pred - ref

    token_error = (
        np.linalg.norm(diff, axis=1)
        / np.maximum(
            np.linalg.norm(ref, axis=1),
            1e-12
        )
    )

    cosine = (
        np.sum(pred * ref, axis=1)
        / np.maximum(
            np.linalg.norm(pred, axis=1)
            * np.linalg.norm(ref, axis=1),
            1e-12
        )
    )

    return {
        "relative_error": float(
            np.linalg.norm(diff)
            / np.linalg.norm(ref)
        ),
        "mean_cosine": float(cosine.mean()),
        "mean_token_error": float(token_error.mean()),
        "p95_token_error": float(
            np.percentile(token_error, 95)
        ),
        "worst_token_error": float(token_error.max())
    }


print("=== COMPENSATED RESIDUAL V2 DOWN PROJECTION ===")

print("AXModel MiB:", MODEL.stat().st_size / 2**20)

snapshot("baseline")

start = time.perf_counter()

runtime = ResidualDown(
    model_path=MODEL,
    headroom=(2.0, 16.0)
)

session = runtime.session

load_seconds = time.perf_counter() - start

print("Load seconds:", load_seconds)

for t in session.get_inputs():
    print("INPUT:", t.name, t.shape, t.dtype)

for t in session.get_outputs():
    print("OUTPUT:", t.name, t.shape, t.dtype)

snapshot("model loaded")

inputs = session.get_inputs()
outputs = session.get_outputs()

assert len(inputs) == 1
assert len(outputs) == 1

assert tuple(inputs[0].shape) == (1, 13824)
assert tuple(outputs[0].shape) == (1, 5120)

input_name = inputs[0].name

with np.load(ROOT / "validation_reference.npz") as data:
    x = data["input"].astype(np.float32)
    student = data["student"].astype(np.float32)
    teacher = data["teacher"].astype(np.float32)

assert x.shape == (4096, 13824)
assert student.shape == (4096, 5120)
assert teacher.shape == student.shape


def run(xb):

    xb = np.ascontiguousarray(
        xb, dtype=np.float32
    )

    return runtime.run(xb)


start = time.perf_counter()
first = run(x[:1])
first_ms = (time.perf_counter() - start) * 1000

assert first.shape == (1, 5120)
assert np.isfinite(first).all()

print("First inference ms:", first_ms)

for _ in range(WARMUP):
    run(x[:1])

print("\nEvaluating all 4096 validation samples")

pred = np.empty_like(student)

latencies = []

for i in range(len(x)):

    start = time.perf_counter()

    pred[i:i+1] = run(x[i:i+1])

    latencies.append(
        (time.perf_counter() - start) * 1000
    )

    if (i + 1) % 512 == 0:
        print(f"Evaluated {i+1}/{len(x)}")

assert np.isfinite(pred).all()

snapshot("validation complete")

print("\nRunning sustained benchmark")

start = time.perf_counter()
count = 0

while time.perf_counter() - start < 30:

    idx = count % len(x)

    run(x[idx:idx+1])

    count += 1

elapsed = time.perf_counter() - start

snapshot("sustained inference")

results = {
    "model_mib": MODEL.stat().st_size / 2**20,
    "load_seconds": load_seconds,
    "first_inference_ms": first_ms,
    "validation_samples": len(x),

    "student_vs_teacher": compare(
        student, teacher
    ),

    "npu_vs_student": compare(
        pred, student
    ),

    "npu_vs_teacher": compare(
        pred, teacher
    ),

    "latency": {
        "mean_ms": float(np.mean(latencies)),
        "median_ms": float(np.median(latencies)),
        "p95_ms": float(
            np.percentile(latencies, 95)
        ),
        "min_ms": float(np.min(latencies)),
        "max_ms": float(np.max(latencies))
    },

    "sustained": {
        "executions": count,
        "seconds": elapsed,
        "executions_per_second": count / elapsed,
        "mean_ms": elapsed / count * 1000
    }
}

results["acceptance"] = {
    "reference_reproduced": abs(
        results["student_vs_teacher"]["relative_error"]
        - 0.1292750983330743
    ) < 0.0001,

    "npu_vs_student_below_3_percent":
        results["npu_vs_student"]["relative_error"]
        < 0.03,

    "npu_vs_teacher_below_15_percent":
        results["npu_vs_teacher"]["relative_error"]
        < 0.15,

    "teacher_cosine_above_099":
        results["npu_vs_teacher"]["mean_cosine"]
        > 0.99
}

results["acceptance"]["npu_vs_student_below_8_percent"] = (
    results["npu_vs_student"]["relative_error"] < 0.08
)

results["headroom"] = [2.0, 16.0]
results["npu_executions_per_projection"] = 2

path = Path(
    "benchmarks/dense_down_residual_v2_results.json"
)

path.write_text(json.dumps(results, indent=2))

print("\n=== RESIDUAL V2 HARDWARE RESULTS ===")

print(json.dumps(results, indent=2))

print("\nSaved:", path)
print("RESIDUAL V2 HARDWARE BENCHMARK COMPLETE")
