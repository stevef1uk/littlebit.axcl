import hashlib
import json
import pathlib
import struct
import tempfile
import unittest
from unittest import mock

import numpy as np

import qwen3_checkpoint_demo as demo


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = pathlib.Path(self.directory.name)
        config = {
            "model_type": "qwen3_moe",
            "hidden_size": demo.HIDDEN,
            "moe_intermediate_size": demo.INTERMEDIATE,
            "num_experts": demo.EXPERTS,
            "num_experts_per_tok": demo.TOP_K,
            "hidden_act": "silu",
            "norm_topk_prob": True,
        }
        config_bytes = json.dumps(config).encode()
        index_bytes = json.dumps({"weight_map": {"weight": "shard.safetensors"}}).encode()
        (self.path / "config.json").write_bytes(config_bytes)
        (self.path / "model.safetensors.index.json").write_bytes(index_bytes)
        self.config_hash = hashlib.sha256(config_bytes).hexdigest()
        self.index_hash = hashlib.sha256(index_bytes).hexdigest()

    def checkpoint(self):
        with mock.patch.object(demo, "CONFIG_SHA256", self.config_hash), mock.patch.object(
            demo, "INDEX_SHA256", self.index_hash
        ):
            return demo.Checkpoint(self.path)

    def shard(self, metadata, data):
        header = json.dumps({"weight": metadata}).encode()
        (self.path / "shard.safetensors").write_bytes(
            struct.pack("<Q", len(header)) + header + data
        )

    def test_reads_bf16_and_validates_shape(self):
        self.shard(
            {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
            struct.pack("<HH", 0x3F80, 0xC000),
        )
        checkpoint = self.checkpoint()
        np.testing.assert_array_equal(
            demo.read_bf16(checkpoint.location("weight", (2,)), (2,)),
            np.asarray([1.0, -2.0], dtype=np.float32),
        )
        with self.assertRaisesRegex(ValueError, "unexpected tensor metadata"):
            checkpoint.location("weight", (1, 2))

    def test_rejects_truncated_tensor(self):
        self.shard({"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}, b"\x00")
        with self.assertRaisesRegex(ValueError, "outside shard"):
            self.checkpoint().location("weight", (2,))

    def test_rejects_nonfinite_tensor(self):
        self.shard(
            {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
            struct.pack("<HH", 0x7F80, 0x3F80),
        )
        location = self.checkpoint().location("weight", (2,))
        with self.assertRaisesRegex(ValueError, "non-finite checkpoint tensor"):
            demo.read_bf16(location, (2,))

    def test_rejects_oversized_header(self):
        (self.path / "shard.safetensors").write_bytes(struct.pack("<Q", demo.MAX_HEADER + 1))
        with self.assertRaisesRegex(ValueError, "invalid safetensors header length"):
            self.checkpoint().location("weight", (2,))

    def test_rejects_checkpoint_metadata_changes(self):
        (self.path / "config.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "metadata hash mismatch"):
            self.checkpoint()

    def test_rejects_shard_path_traversal(self):
        checkpoint = self.checkpoint()
        checkpoint.weights["weight"] = "../shard.safetensors"
        with self.assertRaisesRegex(ValueError, "invalid shard filename"):
            checkpoint.location("weight", (2,))


if __name__ == "__main__":
    unittest.main()
