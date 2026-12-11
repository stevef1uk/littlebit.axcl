import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from export_qwen7b_cpu_int4 import (  # noqa: E402
    MODEL_CONFIG,
    SafetensorsSource,
    copy_bf16_tensor,
    quantize_tensor,
    write_f32_vector,
)


def write_safetensors(directory, tensors):
    weight_map = {}
    header = {}
    payload = bytearray()
    for name, array in tensors.items():
        weight_map[name] = "model.safetensors"
        start = len(payload)
        payload.extend(array.tobytes())
        header[name] = {
            "dtype": "BF16",
            "shape": list(array.shape),
            "data_offsets": [start, len(payload)],
        }

    encoded_header = json.dumps(header, separators=(",", ":")).encode()
    encoded_header += b" " * (-len(encoded_header) % 8)
    with (directory / "model.safetensors").open("wb") as stream:
        stream.write(struct.pack("<Q", len(encoded_header)))
        stream.write(encoded_header)
        stream.write(payload)

    config = {**MODEL_CONFIG, "tie_word_embeddings": False}
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )


class ExporterTests(unittest.TestCase):
    def test_int4_layout_and_bf16_conversions(self):
        source_weights = np.linspace(-2.0, 2.0, 64, dtype=np.float32).reshape(2, 32)
        weight_bf16 = (source_weights.view(np.uint32) >> 16).astype("<u2")
        vector = np.array([1.25, -0.5, 0.0, 3.0], dtype=np.float32)
        vector_bf16 = (vector.view(np.uint32) >> 16).astype("<u2")
        embedding = np.array([[0x3F80, 0xC000]], dtype="<u2")

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            write_safetensors(
                checkpoint,
                {
                    "weight": weight_bf16,
                    "vector": vector_bf16,
                    "embedding": embedding,
                },
            )
            source = SafetensorsSource(checkpoint)
            quant_path = root / "weight.bin"
            report = quantize_tensor(source, "weight", (2, 32), quant_path)

            encoded = np.fromfile(quant_path, dtype=np.uint8).reshape(2, 20)
            scales = encoded[:, :4].copy().view("<f4").reshape(2)
            nibbles = encoded[:, 4:]
            stored = np.concatenate((nibbles & 0x0F, nibbles >> 4), axis=1)
            quantized = stored.astype(np.int16) - 8
            reconstructed = quantized * scales[:, None]
            reference = (weight_bf16.astype(np.uint32) << 16).view(np.float32)
            measured_rmse = np.sqrt(
                np.sum((reconstructed - reference) ** 2)
                / np.sum(reference**2)
            )
            self.assertEqual(report["bytes"], 40)
            self.assertAlmostEqual(report["relative_rmse"], measured_rmse, places=6)

            copied_path = root / "embedding.bin"
            copy_bf16_tensor(source, "embedding", (1, 2), copied_path)
            self.assertEqual(copied_path.read_bytes(), embedding.tobytes())

            vector_path = root / "vector.bin"
            write_f32_vector(source, "vector", 4, vector_path)
            expected_vector = (vector_bf16.astype(np.uint32) << 16).view(np.float32)
            np.testing.assert_array_equal(
                np.fromfile(vector_path, dtype="<f4"), expected_vector
            )


if __name__ == "__main__":
    unittest.main()
