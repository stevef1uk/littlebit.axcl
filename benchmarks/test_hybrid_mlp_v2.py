import json
import time
import subprocess
from pathlib import Path

import numpy as np

from runtime.hybrid_mlp_v2 import HybridMLP


REFERENCE = Path(
    "models/hybrid_mlp_v1/validation_reference.npz"
)

RESULTS = Path(
    "benchmarks/hybrid_mlp_v2_results.json"
)

WARMUP = 10
SUSTAIN_SECONDS = 30


def snapshot(label):

    print(f"\n=== {label} ===", flush=True)

    p = subprocess.run(
        ["/usr/bin/axcl/axcl-smi"],
        capture_output=True,
        text=True
    )

    print(p.stdout, flush=True)

    if p.stderr:
        print(p.stderr, flush=True)

    return p.stdout


def metrics(y, ref):

    y = np.asarray(y, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)

    diff = y - ref

    ref_norm = np.linalg.norm(ref, axis=1)
    y_norm = np.linalg.norm(y, axis=1)

    token_error = (
        np.linalg.norm(diff, axis=1)
        / np.maximum(ref_norm, 1e-12)
    )

    cosine = (
        np.sum(y * ref, axis=1)
        / np.maximum(y_norm * ref_norm, 1e-12)
    )

    return {
        "relative_error": float(
            np.linalg.norm(diff)
            / max(np.linalg.norm(ref), 1e-12)
        ),
        "mean_cosine": float(cosine.mean()),
        "mean_token_error": float(token_error.mean()),
        "p95_token_error": float(
            np.percentile(token_error, 95)
        ),
        "worst_token_error": float(token_error.max()),
        "worst_token_index": int(token_error.argmax())
    }


def latency_stats(values):

    a = np.asarray(values, dtype=np.float64)

    return {
        "mean_ms": float(a.mean()),
        "median_ms": float(np.median(a)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "min_ms": float(a.min()),
        "max_ms": float(a.max())
    }


print("=== COMPLETE HYBRID MLP V2 ===")

print("Loading reference dataset")

with np.load(REFERENCE) as data:

    x = data["input"]
    student_hidden = data["student_hidden"]
    student = data["student"]
    teacher = data["teacher"]

assert x.shape == (4096, 5120)
assert student_hidden.shape == (4096, 13824)
assert student.shape == (4096, 5120)
assert teacher.shape == (4096, 5120)

N = len(x)

reference_metrics = metrics(student, teacher)

print("Samples:", N)

print(
    "FP32 reference:",
    json.dumps(reference_metrics, indent=2)
)

assert abs(
    reference_metrics["relative_error"]
    - 0.129275098
) < 0.0001

baseline_snapshot = snapshot("BASELINE CMM")

mlp = HybridMLP()

loaded_snapshot = snapshot(
    "ALL PROJECTIONS RESIDENT"
)

print("\n=== FIRST EXECUTION ===")

y, h, timings = mlp.run(
    x[0:1], return_details=True
)

assert y.shape == (1, 5120)
assert h.shape == (1, 13824)
assert np.isfinite(y).all()
assert np.isfinite(h).all()

print("First output shape:", y.shape)
print("First hidden shape:", h.shape)
print("First execution timings:", timings)

print("\n=== WARMUP ===")

for i in range(WARMUP):
    mlp.run(x[i:i+1])

print("Warmup complete")

outputs = np.empty_like(student)
hidden_outputs = np.empty_like(student_hidden)

timing_records = {
    "gate_ms": [],
    "up_ms": [],
    "swiglu_ms": [],
    "down_ms": [],
    "total_ms": []
}

print("\n=== FULL VALIDATION ===")

start = time.perf_counter()

for i in range(N):

    y, h, timings = mlp.run(
        x[i:i+1],
        return_details=True
    )

    if not np.isfinite(y).all():
        raise RuntimeError(
            f"Nonfinite MLP output at sample {i}"
        )

    if not np.isfinite(h).all():
        raise RuntimeError(
            f"Nonfinite SwiGLU output at sample {i}"
        )

    outputs[i] = y.reshape(-1)
    hidden_outputs[i] = h.reshape(-1)

    for name, value in timings.items():
        timing_records[name].append(value)

    if (i + 1) % 256 == 0:

        elapsed = time.perf_counter() - start

        print(
            f"{i+1}/{N} samples | "
            f"{elapsed:.2f}s | "
            f"{(i+1)/elapsed:.2f} MLP/s",
            flush=True
        )

validation_seconds = time.perf_counter() - start

validation_snapshot = snapshot(
    "AFTER FULL VALIDATION"
)

print("\n=== ACCURACY ANALYSIS ===")

hidden_metrics = metrics(
    hidden_outputs,
    student_hidden
)

student_metrics = metrics(
    outputs,
    student
)

teacher_metrics = metrics(
    outputs,
    teacher
)

latencies = {
    name: latency_stats(values)
    for name, values in timing_records.items()
}

print(
    "Physical SwiGLU vs simulated:",
    json.dumps(hidden_metrics, indent=2)
)

print(
    "Physical MLP vs FP32 student:",
    json.dumps(student_metrics, indent=2)
)

print(
    "Physical MLP vs original teacher:",
    json.dumps(teacher_metrics, indent=2)
)

print(
    "Latency breakdown:",
    json.dumps(latencies, indent=2)
)

print("\n=== SUSTAINED EXECUTION ===")

count = 0

start = time.perf_counter()

while time.perf_counter() - start < SUSTAIN_SECONDS:

    i = count % N

    mlp.run(x[i:i+1])

    count += 1

elapsed = time.perf_counter() - start

sustained_snapshot = snapshot(
    "AFTER SUSTAINED EXECUTION"
)

mean_ms = latencies["total_ms"]["mean_ms"]
p95_ms = latencies["total_ms"]["p95_ms"]

results = {
    "samples": N,
    "load_seconds": mlp.load_seconds,
    "validation_seconds": validation_seconds,
    "reference_student_vs_teacher": reference_metrics,
    "physical_swiglu_vs_simulated": hidden_metrics,
    "npu_vs_student": student_metrics,
    "npu_vs_teacher": teacher_metrics,
    "latency": latencies,
    "sustained": {
        "executions": count,
        "seconds": elapsed,
        "mlp_per_second": count / elapsed
    },
    "extrapolation_48_layers": {
        "mlp_only_seconds_per_token":
            mean_ms * 48 / 1000,
        "mlp_only_tokens_per_second":
            1000 / (mean_ms * 48)
    },
    "memory_snapshots": {
        "baseline": baseline_snapshot,
        "loaded": loaded_snapshot,
        "after_validation": validation_snapshot,
        "sustained": sustained_snapshot
    },
    "acceptance": {
        "all_4096_samples": N == 4096,
        "reference_reproduced": abs(
            reference_metrics["relative_error"]
            - 0.129275098
        ) < 0.0001,
        "teacher_error_below_15_percent":
            teacher_metrics["relative_error"] < 0.15,
        "teacher_cosine_above_099":
            teacher_metrics["mean_cosine"] > 0.99,
        "mean_latency_below_75ms":
            mean_ms < 75,
        "p95_latency_below_80ms":
            p95_ms < 80,
        "sustained_30_seconds":
            elapsed >= 30
    }
}

RESULTS.write_text(
    json.dumps(results, indent=2)
)

print("\n=== HYBRID MLP HARDWARE RESULTS ===")

print(json.dumps({
    k: v for k, v in results.items()
    if k != "memory_snapshots"
}, indent=2))

print("\n=== ACCEPTANCE ===")

for name, passed in results["acceptance"].items():

    print(
        name,
        "PASS" if passed else "FAIL"
    )

print("\nSaved:", RESULTS)

print("HYBRID MLP HARDWARE BENCHMARK COMPLETE")
