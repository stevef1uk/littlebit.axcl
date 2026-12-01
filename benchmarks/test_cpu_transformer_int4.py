import ctypes
import time
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

lib = ctypes.CDLL(
    str(ROOT / "runtime/libcpu_matvec_int4.so")
)

lib.int4_matvec.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int
]

lib.int4_matvec.restype = None

rng = np.random.default_rng(42)

dtype = np.dtype([
    ("scale", "<f4"),
    ("q", "u1", (16,))
])

specs = [
    ("q_proj",    5120, 5120),
    ("k_proj",    5120, 1024),
    ("v_proj",    5120, 1024),
    ("o_proj",    5120, 5120),
    ("gate_proj", 5120, 13824),
    ("up_proj",   5120, 13824),
    ("down_proj", 13824, 5120)
]

matrices = {}
total_bytes = 0

print("=== ALLOCATING PACKED WEIGHTS ===")

for name, ni, no in specs:
    w = np.empty((no, ni // 32), dtype=dtype)

    w["scale"] = 0.001

    w["q"] = rng.integers(
        0, 256,
        size=w["q"].shape,
        dtype=np.uint8
    )

    x = rng.standard_normal(ni).astype(np.float32)
    y = np.empty(no, dtype=np.float32)

    matrices[name] = (w, x, y, ni, no)
    total_bytes += w.nbytes

    print(f"{name}: {w.nbytes/2**20:.2f} MiB")

print(f"Total weights: {total_bytes/2**20:.2f} MiB")

def run(name, threads):
    w, x, y, ni, no = matrices[name]

    lib.int4_matvec(
        w.ctypes.data,
        x.ctypes.data,
        y.ctypes.data,
        ni, no, threads
    )

print("\n=== NUMERICAL CHECK ===")

run("q_proj", 2)

w, x, y, ni, no = matrices["q_proj"]

packed = w[:128]["q"]

lo = (packed & 15).astype(np.float32) - 8
hi = (packed >> 4).astype(np.float32) - 8

dense = np.concatenate([lo, hi], axis=-1)
dense *= w[:128]["scale"][..., None]
dense = dense.reshape(128, ni)

ref = dense @ x

error = np.linalg.norm(y[:128] - ref)
error /= np.linalg.norm(ref)

print("Relative RMSE:", error)
assert error < 0.01

print("\n=== TRANSFORMER PROJECTION BENCHMARK ===")

for threads in [1, 2, 4]:
    results = {name: [] for name, _, _ in specs}
    totals = []

    for iteration in range(31):
        start_all = time.perf_counter()

        for name, _, _ in specs:
            start = time.perf_counter()

            run(name, threads)

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            if iteration > 0:
                results[name].append(elapsed)

        total = (
            time.perf_counter() - start_all
        ) * 1000

        if iteration > 0:
            totals.append(total)

    print(f"\nThreads: {threads}")

    for name, times in results.items():
        print(
            f"{name:12s} "
            f"Mean={np.mean(times):7.3f} ms "
            f"P95={np.percentile(times,95):7.3f} ms"
        )

    mean = np.mean(totals)

    print(f"TOTAL Mean: {mean:.3f} ms")
    print(f"TOTAL P95: {np.percentile(totals,95):.3f} ms")
    print(f"Bandwidth: {total_bytes/(mean*1e6):.2f} GB/s")

for name, (_, _, y, _, _) in matrices.items():
    assert np.isfinite(y).all(), name

print("\nAll outputs finite: PASS")
