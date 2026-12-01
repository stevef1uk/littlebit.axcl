import sys
import numpy as np

sys.path.insert(0, ".")

from runtime.gate14b_calibrated import PackedGate14B

data = np.load("models/gate14b_tiled_weights.npz")
ref = np.load("models/gate_proj_14b_reference.npz")

model = PackedGate14B()

def reference_factor(x, name):
    K, N = data[f"{name}_matrix_shape"]
    width = int(data["tile_width"])
    outputs = []

    for i, start in enumerate(range(0, N, width)):
        n = min(width, N-start)

        bits = np.unpackbits(
            data[f"{name}_tile{i:03d}"],
            bitorder="little"
        )[:K*n].reshape(K,n)

        w = 1.0 - 2.0 * bits.astype(np.float32)
        outputs.append(x @ w)

    return np.concatenate(outputs, axis=1)

def stats(name, x):
    print(f"\n{name}")
    print("  Min:", x.min())
    print("  Max:", x.max())
    print("  Std:", x.std())
    print("  Abs percentiles 95/99/99.9:",
          np.percentile(np.abs(x), [95,99,99.9]))

def error(name, actual, expected):
    print(name,
          np.linalg.norm(actual-expected) /
          np.linalg.norm(expected))

x = ref["input"].astype(np.float32)
a = x * model.v2

v_ref = reference_factor(a, "V")
v_npu = model.factors["V"].run(a)[0]

h_ref = v_ref * model.rank_scale
h_npu = v_npu * model.rank_scale

u_ref = reference_factor(h_ref, "U")
u_npu = model.factors["U"].run(h_ref)[0]
u_combined = model.factors["U"].run(h_npu)[0]

stats("V input", a)
stats("V reference output", v_ref)
stats("U input", h_ref)
stats("U reference output", u_ref)

print("\n=== ERROR ISOLATION ===")

error("V factor error:", v_npu, v_ref)
error("U factor error:", u_npu, u_ref)
error("Combined factor error:", u_combined, u_ref)

error("Final scaled error:",
      u_combined * model.u1,
      ref["student"])

print("\nDIAGNOSTICS COMPLETE")
