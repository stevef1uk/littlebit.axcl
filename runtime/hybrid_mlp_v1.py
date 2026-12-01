import time
import numpy as np

from runtime.gate14b_joint import PackedGate14B as Gate
from runtime.up14b_joint import PackedGate14B as Up
from runtime.dense_down_residual import ResidualDown


def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -80, 80)))


class HybridMLP:

    def __init__(self):

        start = time.perf_counter()

        print("Loading resident packed gate...", flush=True)
        self.gate = Gate()

        print("Loading resident packed up...", flush=True)
        self.up = Up()

        print("Loading residual INT8 down...", flush=True)
        self.down = ResidualDown(
            headroom=(2.0, 16.0)
        )

        self.load_seconds = time.perf_counter() - start

        print(
            "All three projections resident:",
            self.load_seconds, "seconds",
            flush=True
        )

    def run(self, x, return_details=False):

        x = np.ascontiguousarray(
            x, dtype=np.float32
        ).reshape(1, 5120)

        t0 = time.perf_counter_ns()

        g = self.gate.run(x)
        t1 = time.perf_counter_ns()

        u = self.up.run(x)
        t2 = time.perf_counter_ns()

        hidden = np.ascontiguousarray(
            silu(g) * u,
            dtype=np.float32
        ).reshape(1, 13824)

        t3 = time.perf_counter_ns()

        output = self.down.run(hidden)
        t4 = time.perf_counter_ns()

        if return_details:

            return output, hidden, {
                "gate_ms": (t1 - t0) / 1e6,
                "up_ms": (t2 - t1) / 1e6,
                "swiglu_ms": (t3 - t2) / 1e6,
                "down_ms": (t4 - t3) / 1e6,
                "total_ms": (t4 - t0) / 1e6
            }

        return output
