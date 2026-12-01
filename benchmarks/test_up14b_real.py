import json
import time
import subprocess
from pathlib import Path

import numpy as np

from runtime.up14b_real import PackedGate14B

ROOT = Path("models/up_qat_v1")
SAMPLES = 4096
WARMUP = 10

def snapshot(label):
    print(f"\n=== AXCL-SMI: {label} ===", flush=True)

    result = subprocess.run(
        ["/usr/bin/axcl/axcl-smi"],
        capture_output=True,
        text=True
    )

    print(result.stdout, flush=True)
    return result.stdout


class Metrics:

    def __init__(self):
        self.squared_error = 0.0
        self.target_energy = 0.0
        self.token_errors = []
        self.cosines = []

    def update(self, pred, target):

        p = pred.astype(np.float64).ravel()
        t = target.astype(np.float64).ravel()

        diff = p - t

        error = float(np.dot(diff, diff))
        energy = float(np.dot(t, t))

        self.squared_error += error
        self.target_energy += energy

        self.token_errors.append(
            np.sqrt(error / max(energy, 1e-20))
        )

        denominator = max(
            np.linalg.norm(p) * np.linalg.norm(t),
            1e-20
        )

        self.cosines.append(
            float(np.dot(p, t) / denominator)
        )

    def summary(self):

        mse = (
            self.squared_error
            / max(self.target_energy, 1e-20)
        )

        return {
            "relative_error": float(np.sqrt(mse)),
            "normalized_mse": float(mse),
            "mean_token_relative_error":
                float(np.mean(self.token_errors)),
            "p95_token_relative_error":
                float(np.percentile(self.token_errors, 95)),
            "worst_token_relative_error":
                float(np.max(self.token_errors)),
            "mean_cosine":
                float(np.mean(self.cosines)),
            "minimum_cosine":
                float(np.min(self.cosines))
        }


print("Loading independent coding references")

with np.load(ROOT / "real_test_reference.npz") as data:
    inputs = data["input"]
    student = data["student"]
    teacher = data["teacher"]

assert inputs.shape == (SAMPLES, 5120)
assert student.shape == (SAMPLES, 13824)
assert teacher.shape == (SAMPLES, 13824)

print("Input shape:", inputs.shape)
print("Student shape:", student.shape)
print("Teacher shape:", teacher.shape)

snapshots = {}

snapshots["baseline"] = snapshot("BEFORE MODEL LOAD")

start = time.perf_counter()

model = PackedGate14B()

load_seconds = time.perf_counter() - start

print("Model load seconds:", load_seconds)

snapshots["loaded"] = snapshot("RESIDENT WEIGHTS LOADED")

start = time.perf_counter()

first = model.run(inputs[0:1])

first_ms = (time.perf_counter() - start) * 1000

assert first.shape == (1, 13824)
assert np.isfinite(first).all()

print("First inference ms:", first_ms)

print("\nWarming up")

for i in range(WARMUP):
    model.run(inputs[i:i+1])

npu_student = Metrics()
npu_teacher = Metrics()
student_teacher = Metrics()

latencies = []
v_execute = []
u_execute = []

print("\n=== INDEPENDENT HARDWARE EVALUATION ===")

evaluation_start = time.perf_counter()

for i in range(SAMPLES):

    x = inputs[i:i+1]

    start = time.perf_counter()

    output = model.run(x)

    elapsed = (time.perf_counter() - start) * 1000

    assert output.shape == (1, 13824)
    assert np.isfinite(output).all(), i

    latencies.append(elapsed)

    v_execute.append(
        model.factors["V"].timings[1]
    )

    u_execute.append(
        model.factors["U"].timings[1]
    )

    npu_student.update(output, student[i])
    npu_teacher.update(output, teacher[i])
    student_teacher.update(student[i], teacher[i])

    if (i + 1) % 256 == 0:

        print(
            f"{i+1}/{SAMPLES}",
            "mean latency ms:",
            round(float(np.mean(latencies)), 4),
            "NPU/student error:",
            round(
                np.sqrt(
                    npu_student.squared_error
                    / npu_student.target_energy
                ) * 100, 4
            ),
            "%",
            flush=True
        )

evaluation_seconds = (
    time.perf_counter() - evaluation_start
)

snapshots["evaluated"] = snapshot(
    "AFTER INDEPENDENT EVALUATION"
)

print("\n=== SUSTAINED 30 SECOND TEST ===")

count = 0
start = time.perf_counter()

while time.perf_counter() - start < 30:

    i = count % SAMPLES

    model.run(inputs[i:i+1])

    count += 1

sustained_seconds = time.perf_counter() - start

snapshots["sustained"] = snapshot(
    "IMMEDIATELY AFTER SUSTAINED TEST"
)

result = {
    "samples": SAMPLES,
    "load_seconds": load_seconds,
    "first_inference_ms": first_ms,

    "npu_vs_student": npu_student.summary(),
    "npu_vs_teacher": npu_teacher.summary(),
    "student_vs_teacher": student_teacher.summary(),

    "latency_ms": {
        "min": float(np.min(latencies)),
        "median": float(np.median(latencies)),
        "mean": float(np.mean(latencies)),
        "p95": float(np.percentile(latencies, 95)),
        "max": float(np.max(latencies))
    },

    "mean_v_execute_ms": float(np.mean(v_execute)),
    "mean_u_execute_ms": float(np.mean(u_execute)),

    "evaluation_seconds": evaluation_seconds,

    "sustained": {
        "executions": count,
        "seconds": sustained_seconds,
        "projections_per_second":
            count / sustained_seconds,
        "mean_latency_ms":
            1000 * sustained_seconds / count,
        "binary_factor_weights_per_second":
            count * 70320128 / sustained_seconds
    },

    "axcl_smi": snapshots
}

path = Path(
    "benchmarks/up14b_real_npu_results.json"
)

path.write_text(json.dumps(result, indent=2))

print("\n=== FINAL HARDWARE RESULTS ===")

print(json.dumps(
    {k: v for k, v in result.items()
     if k != "axcl_smi"},
    indent=2
))

print("\nAcceptance checks:")

reference_ok = abs(
    result["student_vs_teacher"]["relative_error"]
    - 0.27417949129726904
) < 0.0001

quantization_ok = (
    result["npu_vs_student"]["relative_error"] < 0.03
)

cosine_ok = (
    result["npu_vs_student"]["mean_cosine"] > 0.999
)

print("Reference consistency:", reference_ok)
print("Quantization error below 3%:", quantization_ok)
print("Mean cosine above 0.999:", cosine_ok)

result["acceptance_checks"] = {
    "reference_consistency": bool(reference_ok),
    "quantization_error_below_3_percent": bool(quantization_ok),
    "mean_cosine_above_0_999": bool(cosine_ok)
}

path.write_text(json.dumps(result, indent=2))

assert reference_ok, "Reference mismatch"

print("\nResults saved:", path)
print("UP PROJECTION HARDWARE EVALUATION COMPLETE")
