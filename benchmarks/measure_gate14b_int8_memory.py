import time
import subprocess
import numpy as np

def snapshot(name):
    print("\n" + "="*60, flush=True)
    print(name, flush=True)
    print("="*60, flush=True)
    subprocess.run(
        ["/usr/bin/axcl/axcl-smi"],
        check=False
    )

snapshot("INT8 BASELINE")

import axengine as axe

session = axe.InferenceSession(
    "models/gate_proj_14b.axmodel",
    providers=["AXCLRTExecutionProvider"]
)

snapshot("INT8 MODEL LOADED")

rng = np.random.default_rng(2028)

x = rng.standard_normal(
    (1,5120)
).astype(np.float32)

feed = {session.get_inputs()[0].name: x}

session.run(None, feed)

snapshot("INT8 AFTER FIRST INFERENCE")

start = time.perf_counter()
count = 0

while time.perf_counter()-start < 30:
    session.run(None, feed)
    count += 1

elapsed = time.perf_counter()-start

print("Executions:", count)
print("Elapsed seconds:", elapsed)
print("Projections/sec:", count/elapsed)
print("Mean latency ms:", elapsed/count*1000)

snapshot("INT8 AFTER SUSTAINED INFERENCE")

time.sleep(15)

print("INT8 MEMORY CHARACTERIZATION COMPLETE")
