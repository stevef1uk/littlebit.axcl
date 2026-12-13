"""CPU-only tests for the isolated M58 INT3 payload format."""

import unittest
import random

from int3_packing import pack_int3, payload_bytes, storage_bytes, unpack_int3


class Int3PackingTests(unittest.TestCase):
    def assert_round_trip(self, codes: list[list[int]]) -> None:
        packed = pack_int3(codes)
        self.assertEqual(len(packed), payload_bytes(len(codes) * len(codes[0])))
        self.assertEqual(unpack_int3(packed, (len(codes), len(codes[0]))), tuple(map(tuple, codes)))

    def test_every_signed_int3_value(self) -> None:
        self.assert_round_trip([[-3, -2, -1, 0, 1, 2, 3]])

    def test_random_codes(self) -> None:
        rng = random.Random(58)
        codes = [[rng.randrange(-3, 4) for _ in range(256)] for _ in range(5)]
        self.assert_round_trip(codes)

    def test_all_negative_and_positive(self) -> None:
        self.assert_round_trip([[-3] * 128, [-3] * 128])
        self.assert_round_trip([[3] * 128, [3] * 128])

    def test_byte_crossings_and_group_boundaries(self) -> None:
        pattern = [-3, -2, -1, 0, 1, 2, 3]
        codes = [[pattern[index % len(pattern)] for index in range(256)] for _ in range(2)]
        self.assert_round_trip(codes)
        self.assertEqual(len(pack_int3(codes)), 2 * 2 * 48)

    def test_final_byte_padding_is_explicit(self) -> None:
        codes = [[-3, 0, 3]]
        packed = pack_int3(codes)
        self.assertEqual(len(packed), 2)
        self.assertEqual(unpack_int3(packed, (1, 3)), ((-3, 0, 3),))
        malformed = packed[:-1] + bytes([packed[-1] | 0b11000000])
        with self.assertRaisesRegex(ValueError, "padding"):
            unpack_int3(malformed, (1, 3))

    def test_invalid_values_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            pack_int3([[-4]])
        with self.assertRaises(ValueError):
            pack_int3([[4]])

        reserved = bytes([0b100]) + bytes(47)
        with self.assertRaisesRegex(ValueError, "reserved"):
            unpack_int3(reserved, (1, 128))

    def test_m58_storage_matches_expected_accounting(self) -> None:
        entry = storage_bytes((13824, 5120))
        self.assertEqual(entry["raw_payload_bytes"], 26542080)
        self.assertEqual(entry["payload_bytes"], 26542080)
        self.assertEqual(entry["scale_bytes"], 1105920)
        self.assertEqual(entry["total_bytes"], 27648064)

    def test_invalid_shape_and_payload_length(self) -> None:
        with self.assertRaises(ValueError):
            unpack_int3(b"", (1, 127))
        with self.assertRaises(ValueError):
            unpack_int3(b"", (1, 128))


if __name__ == "__main__":
    unittest.main()
