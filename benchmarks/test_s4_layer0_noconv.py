import time
import subprocess
import numpy as np
import axengine as axe

MODEL = (
    "models/s4_layer0_noconv/"
    "qwen2_p128_l0_together.axmodel"
)

def smi():
    subprocess.run(
        ["/usr/bin/axcl/axcl-smi"],
        check=False
    )

print("\n=== BASELINE DEVICE MEMORY ===", flush=True)
smi()

t = time.perf_counter()

session = axe.InferenceSession(
    MODEL,
    providers=["AXCLRTExecutionProvider"]
)

print(f"\nLoad time: {time.perf_counter()-t:.3f} s")

print("\n=== LOADED DEVICE MEMORY ===", flush=True)
smi()

rng = np.random.default_rng(2026)

def make_feed(group):
    return {
        m.name: np.zeros(m.shape, dtype=m.dtype)
        for m in session.get_inputs(group)
    }

decode = make_feed(0)
prefill = make_feed(1)

# Identical first-token hidden state.
x = rng.normal(
    0, 0.02, size=(1, 1, 5120)
).astype(np.float32)

decode["input"][:] = x
prefill["input"][:, :1, :] = x

decode["indices"][:] = 0
prefill["indices"][:] = np.arange(
    128, dtype=np.uint32
).reshape(1, 128)

# Match the mask convention used by our
# previously validated Qwen2.5 runtime.
decode["mask"][:] = -65536
decode["mask"][..., -1] = 0

mask = np.triu(
    np.full((128, 128), -65536, dtype=np.float32),
    k=1
)

prefill["mask"][:] = mask.reshape(1, 128, 128)

def execute(feed, group):
    values = session.run(
        None, feed, shape_group=group
    )
    names = [
        m.name for m in session.get_outputs(group)
    ]
    return dict(zip(names, values))

print("\n=== FIRST EXECUTION ===")

for group, feed in [(0, decode), (1, prefill)]:
    t = time.perf_counter()
    result = execute(feed, group)
    elapsed = (time.perf_counter()-t)*1000

    print(f"\nGroup {group}: {elapsed:.3f} ms")

    for name, value in result.items():
        a = value.astype(np.float32)
        print(
            name,
            a.shape,
            "finite:", np.isfinite(a).all(),
            "std:", float(a.std())
        )

print("\n=== DECODE/PREFILL CONSISTENCY ===")

d = execute(decode, 0)
p = execute(prefill, 1)

for name in d:
    a = d[name].astype(np.float64).ravel()
    b = p[name][:, :1, :].astype(
        np.float64
    ).ravel()

    rel = np.linalg.norm(a-b) / max(
        np.linalg.norm(a), 1e-12
    )

    cosine = np.dot(a, b) / max(
        np.linalg.norm(a)*np.linalg.norm(b),
        1e-12
    )

    print(
        f"{name}: relative_error={rel:.8f} "
        f"cosine={cosine:.8f}"
    )

def benchmark(group, feed, runs):
    for _ in range(5):
        execute(feed, group)

    times = []

    for _ in range(runs):
        t = time.perf_counter()
        execute(feed, group)
        times.append(
            (time.perf_counter()-t)*1000
        )

    a = np.asarray(times)

    print(f"\nShape group: {group}")
    print(f"Runs:       {runs}")
    print(f"Mean:       {a.mean():.6f} ms")
    print(f"Median:     {np.median(a):.6f} ms")
    print(f"P95:        {np.percentile(a,95):.6f} ms")
    print(f"Minimum:    {a.min():.6f} ms")
    print(f"Maximum:    {a.max():.6f} ms")

    return a.mean()

print("\n=== LATENCY BENCHMARK ===")

decode_ms = benchmark(0, decode, 100)
prefill_ms = benchmark(1, prefill, 20)

print("\n=== THEORETICAL 48-LAYER THROUGHPUT ===")

print(
    f"Decode: "
    f"{1000/(48*decode_ms):.3f} tokens/s"
)

print(
    f"Prefill: "
    f"{128000/(48*prefill_ms):.3f} tokens/s"
)

print("\n=== FINAL DEVICE MEMORY ===", flush=True)
smi()

print("\nBenchmark complete.", flush=True)
