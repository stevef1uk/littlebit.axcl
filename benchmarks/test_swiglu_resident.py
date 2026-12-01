import json
import time
import subprocess
from pathlib import Path

import numpy as np

from runtime.gate14b_real import PackedGate14B as Gate
from runtime.up14b_real import PackedGate14B as Up

SAMPLES = 256

def snapshot(label):
    print(f"\n=== AXCL-SMI: {label} ===")
    result = subprocess.run(
        ["/usr/bin/axcl/axcl-smi"],
        capture_output=True,
        text=True
    )
    print(result.stdout, flush=True)
    return result.stdout

def silu(x):
    return x / (
        1.0 + np.exp(-np.clip(x, -80, 80))
    )

def relative_error(pred, target):
    p = pred.astype(np.float64)
    t = target.astype(np.float64)

    return float(
        np.linalg.norm(p - t)
        / max(np.linalg.norm(t), 1e-20)
    )

def mean_cosine(pred, target):
    p = pred.astype(np.float64)
    t = target.astype(np.float64)

    numerator = np.sum(p * t, axis=-1)

    denominator = (
        np.linalg.norm(p, axis=-1)
        * np.linalg.norm(t, axis=-1)
    )

    return float(np.mean(
        numerator / np.maximum(denominator, 1e-20)
    ))

with np.load(
    "models/real_qat_v1/real_test_reference.npz"
) as data:
    x = data["input"]
    gate_student = data["student"]
    gate_teacher = data["teacher"]

with np.load(
    "models/up_qat_v1/real_test_reference.npz"
) as data:
    up_x = data["input"]
    up_student = data["student"]
    up_teacher = data["teacher"]

assert np.array_equal(x, up_x)

# Sample across the entire independent dataset.
indices = np.linspace(
    0, len(x) - 1, SAMPLES, dtype=np.int64
)

x = x[indices]
gate_student = gate_student[indices]
gate_teacher = gate_teacher[indices]
up_student = up_student[indices]
up_teacher = up_teacher[indices]

del up_x

student_swiglu = silu(gate_student) * up_student
teacher_swiglu = silu(gate_teacher) * up_teacher

snapshots = {}

snapshots["baseline"] = snapshot("BASELINE")

start = time.perf_counter()

gate = Gate()

snapshots["gate_loaded"] = snapshot("GATE LOADED")

up = Up()

load_seconds = time.perf_counter() - start

snapshots["both_loaded"] = snapshot(
    "GATE AND UP RESIDENT"
)

print("Combined load seconds:", load_seconds)

def run(xb):
    g = gate.run(xb)
    u = up.run(xb)
    return g, u, silu(g) * u

print("\nWarming up")

for i in range(10):
    run(x[i:i+1])

gate_outputs = []
up_outputs = []
swiglu_outputs = []
latencies = []

print("\n=== COMBINED SWIGLU EVALUATION ===")

for i in range(SAMPLES):

    start = time.perf_counter()

    g, u, h = run(x[i:i+1])

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    assert h.shape == (1, 13824)
    assert np.isfinite(h).all()

    gate_outputs.append(g.copy())
    up_outputs.append(u.copy())
    swiglu_outputs.append(h.copy())

    latencies.append(elapsed)

    if (i + 1) % 32 == 0:
        print(
            f"{i+1}/{SAMPLES}",
            "mean ms:",
            round(float(np.mean(latencies)), 4),
            flush=True
        )

gate_outputs = np.concatenate(gate_outputs)
up_outputs = np.concatenate(up_outputs)
swiglu_outputs = np.concatenate(swiglu_outputs)

snapshots["evaluated"] = snapshot(
    "AFTER COMBINED EVALUATION"
)

result = {
    "samples": SAMPLES,
    "load_seconds": load_seconds,

    "gate_npu_vs_student_error":
        relative_error(gate_outputs, gate_student),

    "up_npu_vs_student_error":
        relative_error(up_outputs, up_student),

    "swiglu_student_vs_teacher_error":
        relative_error(student_swiglu, teacher_swiglu),

    "swiglu_npu_vs_student_error":
        relative_error(swiglu_outputs, student_swiglu),

    "swiglu_npu_vs_teacher_error":
        relative_error(swiglu_outputs, teacher_swiglu),

    "swiglu_npu_vs_student_cosine":
        mean_cosine(swiglu_outputs, student_swiglu),

    "swiglu_npu_vs_teacher_cosine":
        mean_cosine(swiglu_outputs, teacher_swiglu),

    "latency_ms": {
        "min": float(np.min(latencies)),
        "median": float(np.median(latencies)),
        "mean": float(np.mean(latencies)),
        "p95": float(np.percentile(latencies, 95)),
        "max": float(np.max(latencies))
    }
}

print("\n=== COMBINED SWIGLU RESULTS ===")
print(json.dumps(result, indent=2))

result["axcl_smi"] = snapshots

path = Path(
    "benchmarks/swiglu_resident_results.json"
)

path.write_text(json.dumps(result, indent=2))

print("\nResults saved:", path)
print("COMBINED SWIGLU EVALUATION COMPLETE")
