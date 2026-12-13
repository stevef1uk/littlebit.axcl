import contextlib
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "results"))
import qwen32b_tp_shard_probe_20261211_2027 as probe


class ShardProbeTests(unittest.TestCase):
    def test_row_and_column_shards_reassemble(self):
        rows = {"q_proj.bin": (128, 128), "gate_proj.bin": (256, 128)}
        cols = {"o_proj.bin": (128, 128), "down_proj.bin": (128, 256)}
        biases = {"q_bias.bin": 128, "k_bias.bin": 64}
        norms = ["input_norm.bin", "post_norm.bin"]
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(
            probe, H=128, I=256, K=64, ROW_SPLIT=rows, COLUMN_SPLIT=cols,
            BIAS_SPLIT=biases, NORMS=norms
        ):
            source = Path(tmp) / "source"
            source.mkdir()
            for name, (height, width) in (rows | cols).items():
                count = height * (width // 32) * probe.BLOCK_BYTES
                (np.arange(count, dtype=np.uint32) % 251).astype("u1").tofile(source / name)
            for name, count in biases.items():
                np.arange(count, dtype="<f4").tofile(source / name)
            for name in norms:
                np.arange(128, dtype="<f4").tofile(source / name)
            dest = Path(tmp) / "shards"
            with patch.object(sys, "argv", ["probe", str(source), str(dest)]):
                with contextlib.redirect_stdout(StringIO()):
                    probe.main()
            for name, (height, width) in (rows | cols).items():
                source_data = np.fromfile(source / name, dtype="V20").reshape(height, width // 32)
                shape = (height // 4, width // 32) if name in rows else (height, width // 128)
                shards = [np.fromfile(dest / f"rank_{rank}" / name, dtype="V20").reshape(shape)
                          for rank in range(4)]
                self.assertTrue(np.array_equal(source_data, np.concatenate(
                    shards, axis=0 if name in rows else 1
                )))
            for name, count in biases.items():
                joined = np.concatenate([
                    np.fromfile(dest / f"rank_{rank}" / name, dtype="<f4")
                    for rank in range(4)
                ])
                np.testing.assert_array_equal(joined, np.arange(count, dtype="<f4"))

    def test_rejects_bad_source_before_creating_destination(self):
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(
            probe, ROW_SPLIT={"q.bin": (32, 32)}, COLUMN_SPLIT={}
        ):
            source = Path(tmp) / "source"
            source.mkdir()
            (source / "q.bin").write_bytes(b"bad")
            dest = Path(tmp) / "shards"
            with patch.object(sys, "argv", ["probe", str(source), str(dest)]):
                with self.assertRaisesRegex(ValueError, "unexpected tensor size"):
                    probe.main()
            self.assertFalse(dest.exists())


if __name__ == "__main__":
    unittest.main()
