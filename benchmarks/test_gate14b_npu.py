import time
from pathlib import Path

import numpy as np
import axengine as axe

ROOT = Path.home() / "dev/littlebit.axcl"

model = ROOT / "models/gate_proj_14b.axmodel"
reference = ROOT / "models/gate_proj_14b_reference.npz"

ref = np.load(reference)

x = ref["input"]
student = ref["student"]
teacher = ref["teacher"]

print("=== TRAINED LITTLEBIT-2 14B NPU TEST ===")
print("Model MiB:", model.stat().st_size / 2**20)

start = time.perf_counter()

session = axe.InferenceSession(
    str(model),
    providers=["AXCLRTExecutionProvider"]
)

print("Load seconds:", time.perf_counter() - start)

for t in session.get_inputs():
    print("INPUT:", t.name, t.shape, t.dtype)

for t in session.get_outputs():
    print("OUTPUT:", t.name, t.shape, t.dtype)

feed = {"input": x}

start = time.perf_counter()
y = session.run(None, feed)[0].copy()

print("First inference ms:",
      (time.perf_counter() - start) * 1000)

assert y.shape == student.shape
assert np.isfinite(y).all()

def compare(name, actual, expected):
    a = actual.astype(np.float64).ravel()
    b = expected.astype(np.float64).ravel()

    diff = a - b

    print("\n===", name, "===")
    print("Relative error:",
          np.linalg.norm(diff) / np.linalg.norm(b))
    print("Cosine:",
          np.dot(a, b) /
          (np.linalg.norm(a) * np.linalg.norm(b)))
    print("RMSE:", np.sqrt(np.mean(diff**2)))
    print("MAE:", np.mean(np.abs(diff)))
    print("Max error:", np.max(np.abs(diff)))

compare("TRAINED STUDENT VS TEACHER",
        student, teacher)

compare("NPU VS TRAINED STUDENT",
        y, student)

compare("NPU VS ORIGINAL TEACHER",
        y, teacher)

print("\n=== PERFORMANCE ===")

for _ in range(10):
    session.run(None, feed)

times = []

for _ in range(100):
    start = time.perf_counter()
    session.run(None, feed)
    times.append(
        (time.perf_counter() - start) * 1000
    )

times = np.array(times)

print("Minimum ms:", times.min())
print("Median ms:", np.median(times))
print("Mean ms:", times.mean())
print("P95 ms:", np.percentile(times, 95))
print("Maximum ms:", times.max())
print("Executions/sec:", 1000 / times.mean())

print("\nBENCHMARK COMPLETE")
