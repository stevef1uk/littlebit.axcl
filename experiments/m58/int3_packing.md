# M58 INT3 packing format

The M58 quantizer returns a two-dimensional row-major tensor of signed INT3
codes. Valid values are `-3` through `3`; the unused three-bit code `100b`
is rejected. Codes are serialized in flattened row-major order, least
significant bit first, with three bits per code. A code may therefore cross a
byte boundary.

G128 groups are contiguous input-column spans of 128 codes per output row.
Each complete group occupies `128 * 3 / 8 = 48` payload bytes, so no padding is
needed between groups. The standalone utility also accepts shapes whose total
code count is not byte-aligned; only the final byte is padded with zero bits.
Group scales and metadata are not part of the payload.

For an M58 weight shape `[rows, columns]`, `columns` must be divisible by 128.
The payload size is `ceil(rows * columns * 3 / 8)`. The storage helper reports
the same 64-byte alignment and 64-byte header convention as
`m58_gptq.py`, with two-byte FP16 scales per G128 group.
