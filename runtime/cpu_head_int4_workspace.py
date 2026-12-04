import ctypes
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/cpu_head_int4"
HIDDEN = 5120
VOCAB = 152064


class CPUHeadINT4Workspace:
    """Experimental output head with reusable normalization workspaces."""

    def __init__(self, threads=2):
        self.threads = threads
        self.weights = np.memmap(
            MODEL / "lm_head_int4.bin", dtype=np.uint8, mode="r"
        )
        self.norm = np.fromfile(MODEL / "norm_fp32.bin", dtype="<f4")
        if self.weights.nbytes != 486604800 or self.norm.shape != (HIDDEN,):
            raise ValueError("Invalid INT4 output-head assets")
        self.lib = ctypes.CDLL(
            str(ROOT / "runtime/libcpu_head_int4_workspace.so")
        )
        self.lib.int4_head_workspace.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int,
        ]
        self.lib.int4_head_workspace.restype = None
        self.normalized = np.empty(HIDDEN, dtype=np.float32)
        self.quantized = np.empty(HIDDEN, dtype=np.int8)
        self.scales = np.empty(HIDDEN // 32, dtype=np.float32)
        self.output = np.empty(VOCAB, dtype=np.float32)
        self.last_timing_ms = 0.0

    def run(self, hidden):
        x = np.asarray(hidden, dtype=np.float32).reshape(HIDDEN)
        if not x.flags.c_contiguous:
            x = np.ascontiguousarray(x)
        started = time.perf_counter()
        self.lib.int4_head_workspace(
            self.weights.ctypes.data, self.norm.ctypes.data, x.ctypes.data,
            self.output.ctypes.data, self.normalized.ctypes.data,
            self.quantized.ctypes.data, self.scales.ctypes.data, self.threads,
        )
        self.last_timing_ms = (time.perf_counter() - started) * 1000.0
        return self.output
