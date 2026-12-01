import time
import numpy as np
from runtime.cpu_head_int4 import CPUHeadINT4

rng = np.random.default_rng(42)
x = rng.standard_normal(5120).astype(np.float32)

head = CPUHeadINT4(threads=2)

print("=== WARMUP ===")
start = time.perf_counter()
y = head.run(x)
print("Cold latency ms:",
      (time.perf_counter() - start) * 1000)

assert np.isfinite(y).all()

print("\n=== NUMERICAL CHECK ===")

dtype = np.dtype([
    ("scale", "<f4"),
    ("q", "u1", (16,))
])

blocks = head.weights.view(dtype).reshape(152064, 160)

rows = rng.choice(152064, 256, replace=False)
selected = blocks[rows]

packed = selected["q"]

lo = (packed & 15).astype(np.float32) - 8
hi = (packed >> 4).astype(np.float32) - 8

w = np.concatenate([lo, hi], axis=-1)
w *= selected["scale"][..., None]
w = w.reshape(256, 5120)

xn = x / np.sqrt(np.mean(x*x) + 1e-6)
xn *= head.norm

reference = w @ xn
actual = y[rows]

relative_rmse = (
    np.linalg.norm(actual - reference)
    / np.linalg.norm(reference)
)

cosine = (
    np.dot(actual, reference)
    / (np.linalg.norm(actual) * np.linalg.norm(reference))
)

print("Relative RMSE:", relative_rmse)
print("Cosine similarity:", cosine)

print("\n=== PERFORMANCE ===")

for threads in [1, 2, 4]:
    head.threads = threads
    times = []

    for i in range(21):
        start = time.perf_counter()
        y = head.run(x)
        ms = (time.perf_counter() - start) * 1000

        if i > 0:
            times.append(ms)

    print(
        f"Threads={threads} "
        f"Mean={np.mean(times):.3f} ms "
        f"P95={np.percentile(times,95):.3f} ms "
        f"Top token={np.argmax(y)}"
    )

print("\nAll logits finite:", np.isfinite(y).all())
