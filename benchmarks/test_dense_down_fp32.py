import time
import json
import subprocess
import numpy as np
import axengine as axe

SI = 0.09190262109041214
ZI = 140

reference = np.load(
    "models/dense_down_v1/validation_reference.npz"
)

inputs = reference["input"].reshape(-1, 13824)
students = reference["student"].reshape(-1, 5120)
teachers = reference["teacher"].reshape(-1, 5120)

print("Validation samples:", len(inputs))

def smi():
    subprocess.run(["/usr/bin/axcl/axcl-smi"])

print("\n=== BASELINE MEMORY ===")
smi()

sessions = {}

paths = {
    "original": (
        "models/dense_down_v1/"
        "down_proj_compensated_int8.axmodel"
    ),
    "fp32": (
        "models/dense_down_fp32_v1/"
        "down_proj_compensated_fp32.axmodel"
    ),
}

for name, path in paths.items():
    t = time.perf_counter()

    sessions[name] = axe.InferenceSession(
        path,
        providers=["AXCLRTExecutionProvider"]
    )

    print(name, "load seconds:",
          time.perf_counter() - t)

    for m in sessions[name].get_inputs():
        print("Input:", m.name, m.shape, m.dtype)

    for m in sessions[name].get_outputs():
        print("Output:", m.name, m.shape, m.dtype)

print("\n=== LOADED MEMORY ===")
smi()

def infer(name, x):
    x = np.ascontiguousarray(
        x.reshape(1, 13824),
        dtype=np.float32
    )

    y = sessions[name].run(
        None, {"input": x}
    )[0].reshape(-1)

    assert np.isfinite(y).all()

    return y

def dynamic_scale(x, headroom=1.0):
    pos = max(float(x.max()), 0.0)
    neg = max(float(-x.min()), 0.0)

    return max(
        pos / ((255-ZI)*SI),
        neg / (ZI*SI),
        1e-8
    ) * headroom

def qdq(x):
    return (
        np.clip(
            np.rint(x/SI) + ZI,
            0, 255
        ) - ZI
    ) * SI

def dynamic_fp32(x):
    scale = dynamic_scale(x)
    return infer("fp32", x/scale) * scale

def residual_fp32(x):
    residual = x.copy()

    output = np.zeros(
        5120, dtype=np.float32
    )

    for _ in range(2):
        scale = dynamic_scale(residual)
        normalized = residual / scale
        quantized = qdq(normalized)

        output += (
            infer("fp32", quantized) * scale
        )

        residual -= quantized * scale

    return output

methods = {
    "original_u8": lambda x: infer("original", x),
    "fixed_fp32": lambda x: infer("fp32", x),
    "dynamic_fp32": dynamic_fp32,
    "residual_fp32": residual_fp32,
}

def evaluate(pred, ref):
    p = pred.astype(np.float64)
    r = ref.astype(np.float64)

    token_error = (
        np.linalg.norm(p-r, axis=1) /
        np.maximum(
            np.linalg.norm(r, axis=1), 1e-12
        )
    )

    cosine = (
        np.sum(p*r, axis=1) /
        np.maximum(
            np.linalg.norm(p, axis=1) *
            np.linalg.norm(r, axis=1),
            1e-12
        )
    )

    return {
        "relative_error": float(
            np.linalg.norm(p-r) /
            max(np.linalg.norm(r), 1e-12)
        ),
        "mean_cosine": float(np.mean(cosine)),
        "p95_token_error": float(
            np.percentile(token_error, 95)
        ),
        "worst_token_error": float(
            np.max(token_error)
        ),
    }

results = {}

for name, method in methods.items():

    print(f"\n=== {name.upper()} ===")

    for x in inputs[:10]:
        method(x)

    predictions = np.empty_like(
        students, dtype=np.float32
    )

    times = []

    for i, x in enumerate(inputs):
        t = time.perf_counter()
        predictions[i] = method(x)
        times.append(
            (time.perf_counter()-t)*1000
        )

        if (i+1) % 512 == 0:
            print("Completed:", i+1)

    result = {
        "student": evaluate(
            predictions, students
        ),
        "teacher": evaluate(
            predictions, teachers
        ),
        "mean_ms": float(np.mean(times)),
        "median_ms": float(np.median(times)),
        "p95_ms": float(
            np.percentile(times, 95)
        ),
    }

    results[name] = result

    print(json.dumps(result, indent=2))

    with open(
        "benchmarks/dense_down_fp32_results.json",
        "w"
    ) as f:
        json.dump(results, f, indent=2)

print("\n=== FINAL MEMORY ===")
smi()

print("\n=== SUMMARY ===")

for name, r in results.items():
    print(
        f"{name:20s}",
        f"Student error: "
        f"{100*r['student']['relative_error']:.4f}%",
        f"Teacher error: "
        f"{100*r['teacher']['relative_error']:.4f}%",
        f"Latency: {r['mean_ms']:.4f} ms"
    )

print("\nDONE")
