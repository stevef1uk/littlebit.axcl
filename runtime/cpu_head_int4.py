import ctypes
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/cpu_head_int4"

HIDDEN = 5120
VOCAB = 152064

class CPUHeadINT4:
    def __init__(self, threads=2):
        self.threads = threads

        self.weights = np.memmap(
            MODEL / "lm_head_int4.bin",
            dtype=np.uint8,
            mode="r"
        )

        self.norm = np.fromfile(
            MODEL / "norm_fp32.bin",
            dtype="<f4"
        )

        assert self.weights.nbytes == 486604800
        assert self.norm.shape == (HIDDEN,)

        self.lib = ctypes.CDLL(
            str(ROOT / "runtime/libcpu_head_int4.so")
        )

        self.lib.int4_head.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int
        ]

        self.lib.int4_head.restype = None

    def run(self, hidden):
        x = np.ascontiguousarray(
            hidden, dtype=np.float32
        ).reshape(HIDDEN)

        output = np.empty(VOCAB, dtype=np.float32)

        self.lib.int4_head(
            self.weights.ctypes.data,
            self.norm.ctypes.data,
            x.ctypes.data,
            output.ctypes.data,
            self.threads
        )

        return output
