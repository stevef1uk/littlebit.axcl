from pathlib import Path
import time
import numpy as np
import axengine as axe

root = Path.home() / "dev/littlebit.axcl"
model = root / "models/qwen_coder_05b_s4_ctx1024"

session = axe.InferenceSession(
    str(model / "qwen2_p128_l0_together.axmodel"),
    providers=["AXCLRTExecutionProvider"]
)

def make_feed(group):
    return {
        t.name: np.zeros(t.shape, dtype=t.dtype)
        for t in session.get_inputs(group)
    }

# Use a real token embedding from the checkpoint.
embedding = np.memmap(
    model / "model.embed_tokens.weight.bfloat16.bin",
    dtype=np.uint16,
    mode="r",
    shape=(151936, 896)
)

decode = make_feed(0)
dtype = decode["input"].dtype

token = np.array(embedding[151644]).view(dtype)

# Decode: first token, no previous history.
decode["input"][0, 0] = token
decode["indices"][0, 0] = 0
decode["mask"].fill(-65536)
decode["mask"][0, 0, -1] = 0

# Prefill: 128-token block with causal attention.
prefill = make_feed(1)
prefill["input"][0, 0] = token
prefill["indices"][0] = np.arange(128, dtype=np.uint32)

prefill["mask"].fill(-65536)

for i in range(128):
    prefill["mask"][0, i, :i+1] = 0

def execute(group, feed):
    start = time.perf_counter()

    values = session.run(
        None,
        feed,
        shape_group=group
    )

    elapsed = (time.perf_counter() - start) * 1000

    result = {
        t.name: np.array(v, copy=True)
        for t, v in zip(
            session.get_outputs(group), values
        )
    }

    print(f"\nGroup {group}: {elapsed:.3f} ms")

    for name, value in result.items():
        print(
            name,
            value.shape,
            value.dtype,
            "finite:", np.isfinite(value).all()
        )

    return result

d = execute(0, decode)
p = execute(1, prefill)

print("\n=== First-token comparison ===")

for name in d:
    a = d[name][0, 0].astype(np.float32)
    b = p[name][0, 0].astype(np.float32)

    error = a - b
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    cosine = np.dot(a, b) / denom if denom else float("nan")

    print(f"\n{name}")
    print("Max error:", np.max(np.abs(error)))
    print("RMSE:", np.sqrt(np.mean(error**2)))
    print("Cosine similarity:", cosine)

print("\n=== Test complete ===")
