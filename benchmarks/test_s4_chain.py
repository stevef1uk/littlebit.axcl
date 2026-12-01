import time
import subprocess
import numpy as np
import axengine as axe

def memory():
    subprocess.run(["/usr/bin/axcl/axcl-smi"])

print("=== BASELINE MEMORY ===")
memory()

sessions = []

for i in range(4):
    path = (
        f"models/s4_layers4/"
        f"qwen2_p128_l{i}_together.axmodel"
    )

    t = time.perf_counter()

    sessions.append(
        axe.InferenceSession(
            path,
            providers=["AXCLRTExecutionProvider"]
        )
    )

    print(
        f"Layer {i} loaded in "
        f"{time.perf_counter()-t:.3f}s"
    )
    memory()

rng = np.random.default_rng(2026)

feeds = []

for s in sessions:
    feed = {
        m.name: np.zeros(m.shape, dtype=m.dtype)
        for m in s.get_inputs(0)
    }

    feed["indices"][:] = 0
    feed["mask"][:] = -65536
    feed["mask"][..., -1] = 0
    feeds.append(feed)

x = rng.normal(
    0, 0.02, size=(1, 1, 5120)
).astype(feeds[0]["input"].dtype)

def run_chain(x):
    h = x

    for s, feed in zip(sessions, feeds):
        feed["input"][:] = h

        outputs = s.run(
            None, feed, shape_group=0
        )

        names = [
            m.name for m in s.get_outputs(0)
        ]

        h = dict(zip(names, outputs))["output"]

    return h

print("\n=== FIRST CHAIN EXECUTION ===")

t = time.perf_counter()
y = run_chain(x)

print("Latency ms:", (time.perf_counter()-t)*1000)
print("Output shape:", y.shape)
print("Finite:", np.isfinite(y.astype(np.float32)).all())

assert np.isfinite(y.astype(np.float32)).all()

for _ in range(10):
    run_chain(x)

times = []

for _ in range(100):
    t = time.perf_counter()
    run_chain(x)
    times.append((time.perf_counter()-t)*1000)

print("\n=== FOUR-LAYER CHAIN ===")
print("Mean ms:", np.mean(times))
print("Median ms:", np.median(times))
print("P95 ms:", np.percentile(times, 95))
print("Projected 48-layer tok/s:",
      1000 / (np.mean(times)*12))

print("\n=== FINAL MEMORY ===")
memory()

print("PASS")
