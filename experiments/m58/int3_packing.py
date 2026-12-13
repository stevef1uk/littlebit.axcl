"""CPU-only packing helpers for the M58 signed INT3 representation.

Codes are valid signed values in [-3, 3]. They are encoded as their low
three two's-complement bits and written in flattened C-order, least
significant bit first. Code 0b100 is reserved and rejected on unpack.
"""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral


INT3_MIN = -3
INT3_MAX = 3
INT3_BITS = 3
GROUP_SIZE = 128
ALIGNMENT = 64
HEADER_BYTES = 64


def _validate_matrix_shape(shape: tuple[int, ...]) -> tuple[int, int]:
    if len(shape) != 2:
        raise ValueError(f"expected a 2-D weight shape, got {shape}")
    rows, columns = shape
    if rows <= 0 or columns <= 0:
        raise ValueError(f"shape dimensions must be positive, got {shape}")
    return rows, columns


def _validate_m58_shape(shape: tuple[int, ...], group_size: int) -> tuple[int, int]:
    rows, columns = _validate_matrix_shape(shape)
    if columns % group_size:
        raise ValueError(
            f"columns ({columns}) must be divisible by group_size ({group_size})"
        )
    return rows, columns


def payload_bytes(num_codes: int, bits: int = INT3_BITS) -> int:
    if num_codes < 0:
        raise ValueError("num_codes must be non-negative")
    if bits != INT3_BITS:
        raise ValueError("this utility only supports 3-bit codes")
    return (num_codes * bits + 7) // 8


def _flatten_codes(codes: Sequence[Sequence[int]]) -> tuple[list[int], tuple[int, int]]:
    if isinstance(codes, (str, bytes)) or not isinstance(codes, Sequence):
        raise TypeError("codes must be a two-dimensional integer sequence")
    rows = list(codes)
    if not rows or isinstance(rows[0], (str, bytes)) or not isinstance(rows[0], Sequence):
        raise ValueError("codes must contain at least one row")
    columns = len(rows[0])
    if columns == 0:
        raise ValueError("code rows must not be empty")
    flat: list[int] = []
    for row in rows:
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence) or len(row) != columns:
            raise ValueError("codes must be rectangular")
        for value in row:
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError("codes must contain integer values")
            if value < INT3_MIN or value > INT3_MAX:
                raise ValueError("codes must be in the signed INT3 range [-3, 3]")
            flat.append(int(value))
    return flat, (len(rows), columns)


def pack_int3(codes: Sequence[Sequence[int]]) -> bytes:
    """Pack a 2-D signed INT3 array into a deterministic byte payload."""
    flat, _ = _flatten_codes(codes)
    packed = bytearray(payload_bytes(len(flat)))
    for index, value in enumerate(flat):
        encoded = value & 0b111
        bit_offset = index * INT3_BITS
        byte_index, shift = divmod(bit_offset, 8)
        packed[byte_index] |= (encoded << shift) & 0xFF
        if shift > 5:
            packed[byte_index + 1] |= (encoded >> (8 - shift)) & 0xFF
    return bytes(packed)


def unpack_int3(
    payload: bytes | bytearray | memoryview, shape: tuple[int, int]
) -> tuple[tuple[int, ...], ...]:
    """Unpack a byte payload and reject malformed codes or padding."""
    rows, columns = _validate_matrix_shape(shape)
    expected = payload_bytes(rows * columns)
    raw = bytes(payload)
    if len(raw) != expected:
        raise ValueError(f"payload has {len(raw)} bytes; expected {expected}")

    total_bits = rows * columns * INT3_BITS
    used_bits = total_bits % 8
    if used_bits and raw[-1] & (0xFF << used_bits):
        raise ValueError("non-zero bits found in final-byte padding")

    result: list[int] = []
    for index in range(rows * columns):
        bit_offset = index * INT3_BITS
        byte_index, shift = divmod(bit_offset, 8)
        encoded = raw[byte_index] >> shift
        if shift > 5:
            encoded |= raw[byte_index + 1] << (8 - shift)
        encoded &= 0b111
        if encoded == 0b100:
            raise ValueError("payload contains reserved signed INT3 code 100b")
        result.append(encoded - 8 if encoded >= 4 else encoded)
    return tuple(
        tuple(result[row * columns : (row + 1) * columns]) for row in range(rows)
    )


def storage_bytes(
    shape: tuple[int, int],
    group_size: int = GROUP_SIZE,
    alignment: int = ALIGNMENT,
    header_bytes: int = HEADER_BYTES,
) -> dict[str, int]:
    """Return M58-style payload, FP16-scale, header and total byte counts."""
    rows, columns = _validate_m58_shape(shape, group_size)
    if alignment <= 0 or header_bytes < 0:
        raise ValueError("alignment must be positive and header_bytes non-negative")
    groups = rows * (columns // group_size)
    raw_payload = payload_bytes(rows * columns)
    raw_scales = groups * 2
    aligned_payload = (raw_payload + alignment - 1) // alignment * alignment
    aligned_scales = (raw_scales + alignment - 1) // alignment * alignment
    return {
        "groups": groups,
        "raw_payload_bytes": raw_payload,
        "payload_bytes": aligned_payload,
        "scale_bytes": aligned_scales,
        "header_bytes": header_bytes,
        "total_bytes": aligned_payload + aligned_scales + header_bytes,
    }


__all__ = ["pack_int3", "payload_bytes", "storage_bytes", "unpack_int3"]
