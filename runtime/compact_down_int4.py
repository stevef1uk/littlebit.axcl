"""Experimental adapter for LittleBit compact G32 down weights."""

import ctypes
from pathlib import Path

import numpy as np


HIDDEN = 5120
INTERMEDIATE = 13824
GROUP_SIZE = 32
BLOCK_BYTES = 20
GROUPS = INTERMEDIATE // GROUP_SIZE
BLOCK_DTYPE = np.dtype(
    [("scale", "<f4"), ("q", "u1", (16,))],
    align=False,
)


def _validate_weights(packed, scales):
    packed = np.asarray(packed)
    scales = np.asarray(scales)
    if packed.shape != (HIDDEN, GROUPS * 16) or packed.dtype != np.uint8:
        raise ValueError(
            f"down_packed must be uint8 [{HIDDEN},{GROUPS * 16}]"
        )
    if scales.shape != (HIDDEN, GROUPS) or scales.dtype != np.float16:
        raise ValueError(
            f"down_scales must be float16 [{HIDDEN},{GROUPS}]"
        )
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("down_scales must be finite and positive")
    return packed, scales


def _signed_nibbles(block):
    low = (block & 0x0F).astype(np.int16)
    high = (block >> 4).astype(np.int16)
    low = np.where(low >= 8, low - 16, low)
    high = np.where(high >= 8, high - 16, high)
    return low, high


def repack_compact_down(packed, scales):
    """Recode signed INT4 nibbles into the native kernel's offset-8 layout."""
    packed, scales = _validate_weights(packed, scales)
    source = packed.reshape(HIDDEN, GROUPS, 16)
    blocks = np.empty((HIDDEN, GROUPS), dtype=BLOCK_DTYPE)
    blocks["scale"] = scales.astype("<f4")

    for group in range(GROUPS):
        low, high = _signed_nibbles(source[:, group, :])
        if low.min() < -7 or high.min() < -7 \
                or low.max() > 7 or high.max() > 7:
            raise ValueError("compact down codes exceed the supported [-7,7]")
        codes = np.empty((HIDDEN, GROUP_SIZE), dtype=np.int16)
        codes[:, 0::2] = low
        codes[:, 1::2] = high
        recoded_low = (codes[:, :16] + 8).astype(np.uint8)
        recoded_high = (codes[:, 16:] + 8).astype(np.uint8)
        blocks["q"][:, group, :] = (
            recoded_low | (recoded_high << 4)
        )

    if blocks.dtype.itemsize != BLOCK_BYTES:
        raise RuntimeError("native INT4 block layout is not 20 bytes")
    return np.ascontiguousarray(blocks)


def compact_down_fp32(hidden, packed, scales):
    """Streaming FP32-activation reference using the compact INT4 weights."""
    packed, scales = _validate_weights(packed, scales)
    hidden = np.asarray(hidden, dtype=np.float32)
    if hidden.ndim != 2 or hidden.shape[1] != INTERMEDIATE:
        raise ValueError(
            f"hidden must have shape [N,{INTERMEDIATE}]"
        )
    if not np.isfinite(hidden).all():
        raise ValueError("hidden contains nonfinite values")

    source = packed.reshape(HIDDEN, GROUPS, 16)
    scale32 = scales.astype(np.float32)
    output = np.zeros((hidden.shape[0], HIDDEN), dtype=np.float32)

    for group in range(GROUPS):
        low, high = _signed_nibbles(source[:, group, :])
        codes = np.empty((HIDDEN, GROUP_SIZE), dtype=np.int8)
        codes[:, 0::2] = low
        codes[:, 1::2] = high
        weight = codes.astype(np.float32)
        weight *= scale32[:, group, None]
        start = group * GROUP_SIZE
        output += hidden[:, start:start + GROUP_SIZE] @ weight.T

    return output


class CompactDownINT4:
    """Run compact down weights with the existing ARM INT4 matvec kernel."""

    def __init__(self, library_path, packed, scales, threads=2):
        if threads <= 0:
            raise ValueError("threads must be positive")
        self.weights = repack_compact_down(packed, scales)
        self.threads = threads
        self.library = ctypes.CDLL(str(Path(library_path)))
        self.library.int4_matvec.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.library.int4_matvec.restype = None

    def matvec(self, hidden):
        hidden = np.ascontiguousarray(hidden, dtype=np.float32).reshape(-1)
        if hidden.shape != (INTERMEDIATE,):
            raise ValueError(
                f"hidden must contain {INTERMEDIATE} values"
            )
        if not np.isfinite(hidden).all():
            raise ValueError("hidden contains nonfinite values")
        output = np.empty(HIDDEN, dtype=np.float32)
        self.library.int4_matvec(
            self.weights.ctypes.data,
            hidden.ctypes.data,
            output.ctypes.data,
            INTERMEDIATE,
            HIDDEN,
            self.threads,
        )
        if not np.isfinite(output).all():
            raise FloatingPointError("INT4 down kernel produced nonfinite values")
        return output
