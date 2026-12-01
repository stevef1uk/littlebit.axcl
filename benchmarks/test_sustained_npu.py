import sys
import time
import numpy as np
import axengine as axe

sys.path.insert(0, ".")

from runtime.resident_weights import ResidentWeights

session = axe.InferenceSession(
    "models/binary_s8lut_2048_blocked.axmodel",
    providers=["AXCLRTExecutionProvider"]
)

resident = ResidentWeights(session)
rng = np.random.default_rng(42)

packed = rng.integers(
    0, 256, size=(1, 16, 32768),
    dtype=np.int32
).astype(np.uint8)

x = rng.standard_normal((1, 2048)).astype(np.float32)

resident.set_weights(packed)

print("Starting 60-second sustained NPU workload",
      flush=True)

start = time.perf_counter()
count = 0

while time.perf_counter() - start < 60:
    resident.run(x)
    count += 1

elapsed = time.perf_counter() - start

print("Executions:", count)
print("Executions/sec:", count / elapsed)
print("Billion weights/sec:",
      count * 2048 * 2048 / elapsed / 1e9)
