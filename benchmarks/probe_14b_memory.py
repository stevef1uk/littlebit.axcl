import subprocess
import time
from pathlib import Path

import axengine as axe

MODEL = Path("models/qwen_coder_14b_s4_ctx1024")
PROVIDERS = ["AXCLRTExecutionProvider"]

def smi(label):
    print(f"\n=== {label} ===", flush=True)
    subprocess.run(["/usr/bin/axcl/axcl-smi"])

def load(name):
    path = MODEL / name
    print("\nLoading:", path, flush=True)
    print("File MiB:", path.stat().st_size / 1024**2)

    start = time.perf_counter()

    session = axe.InferenceSession(
        str(path),
        providers=PROVIDERS
    )

    print("Load seconds:", time.perf_counter() - start)

    for group in range(session._sess._shape_count):
        print("Shape group:", group)

        for t in session.get_inputs(group):
            print("INPUT", t.name, t.shape, t.dtype)

        for t in session.get_outputs(group):
            print("OUTPUT", t.name, t.shape, t.dtype)

    return session

smi("BASELINE")

layer = load("qwen2_p128_l0_together.axmodel")

smi("LAYER ZERO LOADED")

head = load("qwen2_post.axmodel")

smi("LAYER ZERO AND OUTPUT HEAD LOADED")

print("\nPROBE COMPLETE", flush=True)
