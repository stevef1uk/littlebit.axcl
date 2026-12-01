import sys
import time
import numpy as np

sys.path.insert(0, ".")

from runtime.gate14b_calibrated import PackedGate14B

data = np.load("models/gate_proj_14b_reference.npz")

x = data["input"].astype(np.float32)
student = data["student"].astype(np.float32)
teacher = data["teacher"].astype(np.float32)

print("=== LOADING PACKED PROJECTION ===")

start = time.perf_counter()
model = PackedGate14B()
print("Load seconds:", time.perf_counter()-start)

print("\n=== FIRST INFERENCE ===")

start = time.perf_counter()
y = model.run(x)
print("First inference ms:",
      (time.perf_counter()-start)*1000)

assert y.shape == student.shape
assert np.isfinite(y).all()

def compare(name, a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()

    print(name)
    print("  Relative error:",
          np.linalg.norm(a-b)/np.linalg.norm(b))
    print("  Cosine:",
          np.dot(a,b) /
          (np.linalg.norm(a)*np.linalg.norm(b)))
    print("  RMSE:",
          np.sqrt(np.mean((a-b)**2)))

compare("Packed NPU vs trained student", y, student)
compare("Packed NPU vs original teacher", y, teacher)
compare("Trained student vs teacher", student, teacher)

print("\n=== PERFORMANCE ===")

for _ in range(10):
    model.run(x)

elapsed = []
v_times = []
u_times = []

for _ in range(100):
    start = time.perf_counter()
    model.run(x)

    elapsed.append(
        (time.perf_counter()-start)*1000
    )

    v_times.append(model.factors["V"].timings[1])
    u_times.append(model.factors["U"].timings[1])

mean = np.mean(elapsed)

print("Min ms:", np.min(elapsed))
print("Median ms:", np.median(elapsed))
print("Mean ms:", mean)
print("P95 ms:", np.percentile(elapsed,95))
print("Max ms:", np.max(elapsed))

print("V execute ms:", np.mean(v_times))
print("U execute ms:", np.mean(u_times))

print("Projections/sec:", 1000/mean)
print("Billion weights/sec:", 70320128/mean/1e6)

print("\nBENCHMARK COMPLETE")
