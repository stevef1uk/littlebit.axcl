import sys
import time
import subprocess
import numpy as np

sys.path.insert(0, ".")

def snapshot(name):
    print("\n" + "="*60, flush=True)
    print(name, flush=True)
    print("="*60, flush=True)

    subprocess.run(
        ["/usr/bin/axcl/axcl-smi"],
        check=False
    )

snapshot("BASELINE - BEFORE MODEL LOAD")

from runtime.gate14b_calibrated import PackedGate14B

model = PackedGate14B()

snapshot("BOTH FACTORS LOADED - WEIGHTS RESIDENT")

rng = np.random.default_rng(2028)

x = rng.standard_normal(
    (1,5120)
).astype(np.float32)

model.run(x)

snapshot("AFTER FIRST INFERENCE")

print("\nRunning sustained inference for 30 seconds",
      flush=True)

start = time.perf_counter()
count = 0

while time.perf_counter()-start < 30:
    model.run(x)
    count += 1

elapsed = time.perf_counter()-start

print("Executions:", count)
print("Elapsed seconds:", elapsed)
print("Projections/sec:", count/elapsed)
print("Billion weights/sec:",
      count*70320128/elapsed/1e9)

snapshot("AFTER SUSTAINED INFERENCE")

print("\nHolding allocations for 15 seconds",
      flush=True)

time.sleep(15)

print("MEMORY CHARACTERIZATION COMPLETE")
