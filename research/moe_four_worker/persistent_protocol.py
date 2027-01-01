"""Private bounded IPC and FP32 bindings for the persistent experiment."""

import ctypes
import json
import struct

import numpy as np


MAGIC = 0x3250524D
VERSION = 1
HEADER = struct.Struct("<IIII")
MAX_META = 256 * 1024
MAX_DATA = 8 * 1024 * 1024


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def encode(message, data=b""):
    metadata = json.dumps(message, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if not metadata or len(metadata) > MAX_META or len(data) > MAX_DATA:
        raise ValueError("persistent frame exceeds bounds")
    return HEADER.pack(MAGIC, VERSION, len(metadata), len(data)) + metadata + data


def decode(frame):
    if len(frame) < HEADER.size:
        raise ValueError("truncated persistent frame")
    magic, version, meta_size, data_size = HEADER.unpack_from(frame)
    if (magic != MAGIC or version != VERSION or not 1 <= meta_size <= MAX_META
            or data_size > MAX_DATA or len(frame) != HEADER.size + meta_size + data_size):
        raise ValueError("invalid persistent frame")
    metadata = json.loads(frame[HEADER.size:HEADER.size + meta_size],
                          object_pairs_hook=_unique_pairs, parse_constant=_invalid_constant)
    if not isinstance(metadata, dict):
        raise ValueError("invalid persistent message")
    return metadata, frame[HEADER.size + meta_size:]


def read_exact(sock, size):
    result = bytearray()
    while len(result) < size:
        part = sock.recv(size - len(result))
        if not part:
            raise EOFError("persistent peer closed")
        result.extend(part)
    return bytes(result)


def receive(sock):
    header = read_exact(sock, HEADER.size)
    magic, version, meta_size, data_size = HEADER.unpack(header)
    if magic != MAGIC or version != VERSION or not 1 <= meta_size <= MAX_META or data_size > MAX_DATA:
        raise ValueError("invalid persistent frame header")
    return decode(header + read_exact(sock, meta_size + data_size))


class Route(ctypes.Structure):
    _fields_ = [("token", ctypes.c_uint32), ("expert", ctypes.c_uint32),
                ("weight", ctypes.c_float)]


class Math:
    def __init__(self, path):
        self.library = ctypes.CDLL(str(path))
        fptr = ctypes.POINTER(ctypes.c_float)
        size = ctypes.c_size_t
        err = ctypes.POINTER(ctypes.c_char)
        self.library.persistent_plan.argtypes = [
            fptr, size, size, size, size, ctypes.POINTER(Route), size, err, size
        ]
        self.library.persistent_plan.restype = ctypes.c_int
        self.library.persistent_expert.argtypes = [
            fptr, fptr, fptr, fptr, size, size, size, size, fptr, size, err, size
        ]
        self.library.persistent_expert.restype = ctypes.c_int
        self.pointer = fptr

    def plan(self, logits, top_k):
        if (logits.dtype != np.float32 or logits.ndim != 2 or not logits.flags.c_contiguous
                or not np.isfinite(logits).all()):
            raise ValueError("invalid router tensor")
        tokens, experts = logits.shape
        if not 1 <= tokens <= 64 or not 1 <= experts <= 128 or not 1 <= top_k <= min(8, experts):
            raise ValueError("invalid router dimensions")
        routes = (Route * (tokens * top_k))()
        error = ctypes.create_string_buffer(512)
        if self.library.persistent_plan(
            logits.ctypes.data_as(self.pointer), tokens, experts, logits.size, top_k,
            routes, len(routes), error, len(error)
        ):
            raise ValueError(error.value.decode("utf-8", errors="replace"))
        return [(int(route.token), int(route.expert), np.float32(route.weight)) for route in routes]

    def expert(self, weights, activation):
        if (len(weights) != 3 or activation.ndim != 1 or activation.dtype != np.float32
                or not activation.flags.c_contiguous):
            raise ValueError("invalid expert input")
        intermediate, hidden = weights[0].shape
        if (activation.shape != (hidden,) or any(
            matrix.dtype != np.float32 or not matrix.flags.c_contiguous
            for matrix in weights
        ) or weights[1].shape != (intermediate, hidden)
                or weights[2].shape != (hidden, intermediate)):
            raise ValueError("invalid expert weight shapes")
        result = np.empty(hidden, dtype=np.float32)
        error = ctypes.create_string_buffer(512)
        args = [value.ctypes.data_as(self.pointer) for value in (*weights, activation)]
        if self.library.persistent_expert(
            *args, hidden, intermediate, hidden * intermediate, hidden,
            result.ctypes.data_as(self.pointer), hidden, error, len(error)
        ):
            raise ValueError(error.value.decode("utf-8", errors="replace"))
        return result
