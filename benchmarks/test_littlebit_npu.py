import time
import numpy as np
import axengine as axe
import onnxruntime as ort
from pathlib import Path

root = Path.home() / "dev/littlebit.axcl"
model = root / "models/littlebit_linear.axmodel"

print("=== LittleBit AX8850 benchmark ===")
print("Model:", model)
print("Size MiB:", model.stat().st_size / 1024**2)

start = time.perf_counter()

npu = axe.InferenceSession(
    str(model),
    providers=["AXCLRTExecutionProvider"]
)

print("Load time:", time.perf_counter() - start, "s")

print("\n=== Inputs ===")
for t in npu.get_inputs():
    print(t.name, t.shape, t.dtype)

print("\n=== Outputs ===")
for t in npu.get_outputs():
    print(t.name, t.shape, t.dtype)

rng = np.random.default_rng(123)
x = rng.standard_normal((1, 2048)).astype(np.float32)

meta = npu.get_inputs()[0]
assert len(npu.get_inputs()) == 1
assert tuple(meta.shape) == x.shape
assert np.dtype(meta.dtype) == np.dtype(np.float32)

feed = {meta.name: x}

start = time.perf_counter()
y_npu = npu.run(None, feed)[0].copy()
first_ms = (time.perf_counter() - start) * 1000

print("\n=== First LittleBit NPU inference ===")
print("Latency ms:", first_ms)
print("Output shape:", y_npu.shape)
print("Output dtype:", y_npu.dtype)
print("All finite:", np.isfinite(y_npu).all())
print("First 10 values:", y_npu.flatten()[:10])

cpu = ort.InferenceSession(
    str(root / "models/littlebit_linear.onnx"),
    providers=["CPUExecutionProvider"]
)

y_ref = cpu.run(None, {"input": x})[0]

a = y_npu.astype(np.float64).flatten()
b = y_ref.astype(np.float64).flatten()

assert a.shape == b.shape

error = a - b
cosine = np.dot(a, b) / (
    np.linalg.norm(a) * np.linalg.norm(b)
)

print("\n=== Numerical accuracy ===")
print("Max absolute error:", np.max(np.abs(error)))
print("Mean absolute error:", np.mean(np.abs(error)))
print("RMSE:", np.sqrt(np.mean(error**2)))
print("Cosine similarity:", cosine)

for _ in range(10):
    npu.run(None, feed)

times = []

for _ in range(100):
    start = time.perf_counter()
    npu.run(None, feed)
    times.append((time.perf_counter() - start) * 1000)

print("\n=== NPU benchmark: 100 runs ===")
print("Min ms:", np.min(times))
print("Median ms:", np.median(times))
print("Mean ms:", np.mean(times))
print("P95 ms:", np.percentile(times, 95))
print("Max ms:", np.max(times))
print("Executions/sec:", 1000 / np.mean(times))

print("\n=== Benchmark complete ===")
