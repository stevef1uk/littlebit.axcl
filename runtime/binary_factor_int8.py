"""ctypes adapter for the isolated ARM packed-binary factor benchmark."""

import ctypes
from pathlib import Path

import numpy as np


class BinaryFactorINT8:
    def __init__(self, library_path, packed, output_scale=1.0, threads=2):
        packed = np.ascontiguousarray(packed, dtype="<u4")
        if packed.ndim != 2:
            raise ValueError("packed weights must be a 2-D uint32 array")
        if threads <= 0:
            raise ValueError("threads must be positive")
        self.packed = packed
        self.output_scale = float(output_scale)
        self.threads = threads
        self.library = ctypes.CDLL(str(Path(library_path)))
        self.library.binary_matvec_int8.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_int,
        ]
        self.library.binary_matvec_int8.restype = None

    def matvec(self, values, scales):
        values = np.ascontiguousarray(values, dtype=np.int8).reshape(-1)
        scales = np.ascontiguousarray(scales, dtype=np.float32).reshape(-1)
        expected = self.packed.shape[1]
        if values.size != expected * 32 or scales.size != expected:
            raise ValueError("input length does not match packed factors")
        output = np.empty(self.packed.shape[0], dtype=np.float32)
        self.library.binary_matvec_int8(
            self.packed.ctypes.data,
            values.ctypes.data,
            scales.ctypes.data,
            output.ctypes.data,
            values.size,
            output.size,
            self.output_scale,
            self.threads,
        )
        if not np.isfinite(output).all():
            raise FloatingPointError("binary factor kernel produced nonfinite output")
        return output
