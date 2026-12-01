import numpy as np
import axengine as axe

paths = [
    "models/s4_layer0/qwen2_p128_l0_together.axmodel",
    "models/s4_layer0_noconv/qwen2_p128_l0_together.axmodel"
]

sessions = [
    axe.InferenceSession(
        p, providers=["AXCLRTExecutionProvider"]
    )
    for p in paths
]

rng = np.random.default_rng(2026)
all_exact = True

for group in (0, 1):
    print(f"\n=== SHAPE GROUP {group} ===")

    stats = {}

    for trial in range(20):
        feed = {
            m.name: np.zeros(m.shape, dtype=m.dtype)
            for m in sessions[0].get_inputs(group)
        }

        feed["input"][:] = rng.normal(
            0, 0.02, size=feed["input"].shape
        )

        if group == 0:
            feed["indices"][:] = 0
            feed["mask"][:] = -65536
            feed["mask"][..., -1] = 0
        else:
            feed["indices"][:] = np.arange(
                128, dtype=np.uint32
            ).reshape(1, 128)

            feed["mask"][:] = np.triu(
                np.full((128, 128), -65536,
                        dtype=np.float32),
                k=1
            ).reshape(1, 128, 128)

        a, b = [
            s.run(None, feed, shape_group=group)
            for s in sessions
        ]

        names = [
            m.name for m in
            sessions[0].get_outputs(group)
        ]

        for name, x, y in zip(names, a, b):
            exact = np.array_equal(x, y)
            all_exact &= exact

            x = x.astype(np.float64)
            y = y.astype(np.float64)

            diff = np.max(np.abs(x-y))
            rel = np.linalg.norm(x-y) / max(
                np.linalg.norm(x), 1e-12
            )

            r = stats.setdefault(name, [0, 0., 0.])
            r[0] += int(exact)
            r[1] = max(r[1], diff)
            r[2] = max(r[2], rel)

    for name, (exact, diff, rel) in stats.items():
        print(
            f"{name}: exact={exact}/20 "
            f"max_abs={diff:.10e} "
            f"max_rel={rel:.10e}"
        )

print("\n=== FINAL RESULT ===")
print("PASS: exact equality" if all_exact
      else "Differences detected")
