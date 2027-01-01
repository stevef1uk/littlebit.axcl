import hashlib
import os
import pathlib
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import numpy as np

from persistent_checkpoint import CheckpointFingerprint
from persistent_protocol import HEADER, MAGIC, MAX_DATA, MAX_META, VERSION, decode, encode
from persistent_runtime import PersistentRuntime
from persistent_worker import Worker
from qwen3_layer import AttentionCache, execute_layers


LIBRARY = os.environ.get("MOE_PERSISTENT_LIBRARY")


class FixtureCheckpoint:
    def __init__(self, path, scale=1):
        self.path = pathlib.Path(path)
        self.config = {"hidden_size": 2, "moe_intermediate_size": 2, "num_experts": 8,
                       "num_experts_per_tok": 2, "num_hidden_layers": 2}
        self.weights = {}
        self.offsets = {}
        self.path.joinpath("config.json").write_text("fixture", encoding="utf-8")
        self.path.joinpath("model.safetensors.index.json").write_text("fixture", encoding="utf-8")
        data = bytearray()
        for layer in range(2):
            for expert in range(8):
                for projection in ("gate", "up", "down"):
                    name = f"model.layers.{layer}.mlp.experts.{expert}.{projection}_proj.weight"
                    self.weights[name] = "shard.bin"
                    self.offsets[name] = len(data)
                    number = np.float32(scale * (layer + 1) * (expert + 1) / 16)
                    matrix = np.asarray([[number, 0], [0, number]], dtype=np.float32)
                    data.extend((matrix.view(np.uint32) >> 16).astype("<u2").tobytes())
        self.path.joinpath("shard.bin").write_bytes(data)

    def location(self, name, shape):
        if shape != (2, 2):
            raise ValueError("unexpected fixture shape")
        return self.path / self.weights[name], self.offsets[name]


@unittest.skipUnless(LIBRARY, "set MOE_PERSISTENT_LIBRARY to the built shared library")
class PersistentTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.checkpoint = FixtureCheckpoint(self.directory.name)
        self.fingerprint = CheckpointFingerprint(self.checkpoint)
        self.pools = []
        self.addCleanup(self.close_pools)
        self.stages = {
            "post_norm": np.asarray([[1, 2]], dtype=np.float32),
            "router_logits": np.asarray([[8, 7, 0, 0, 0, 0, 0, 0]], dtype=np.float32),
        }

    def close_pools(self):
        for pool in self.pools:
            pool.close()

    def pool(self, capacity):
        pool = PersistentRuntime(self.checkpoint, self.fingerprint, LIBRARY, capacity)
        self.pools.append(pool)
        return pool

    def test_reuses_workers_and_layer_specific_weights(self):
        pool = self.pool(2)
        pids = [pool.processes[i].pid for i in range(4)]
        first, _, cold, _ = pool.run(self.checkpoint, self.stages, [[0, 1]], 0)
        repeated, _, warm, _ = pool.run(self.checkpoint, self.stages, [[0, 1]], 0)
        other, _, _, _ = pool.run(self.checkpoint, self.stages, [[0, 1]], 1)
        restored, _, restored_stats, _ = pool.run(self.checkpoint, self.stages, [[0, 1]], 0)
        np.testing.assert_array_equal(first, repeated)
        np.testing.assert_array_equal(first, restored)
        self.assertFalse(np.array_equal(first, other))
        self.assertEqual(int(cold["cache_misses"][0]), 2)
        self.assertEqual(int(warm["cache_hits"][0]), 2)
        self.assertEqual(int(restored_stats["cache_hits"][0]), 2)
        self.assertEqual(pids, [pool.processes[i].pid for i in range(4)])

    def test_eviction_and_concurrent_requests(self):
        pool = self.pool(1)
        stages = dict(self.stages, router_logits=np.asarray([[8, 0, 0, 0, 7, 0, 0, 0]], dtype=np.float32))
        one, _, first, _ = pool.run(self.checkpoint, stages, [[0, 4]], 0)
        two, _, second, _ = pool.run(self.checkpoint, stages, [[0, 4]], 0)
        self.assertEqual(int(first["cache_misses"][0]), 2)
        self.assertEqual(int(second["cache_misses"][0]), 2)
        np.testing.assert_array_equal(one, two)
        with ThreadPoolExecutor(max_workers=2) as threads:
            results = list(threads.map(lambda _: pool.run(self.checkpoint, stages, [[0, 4]], 0)[0],
                                       range(2)))
        for result in results:
            np.testing.assert_array_equal(result, one)
        _, _, stats, _ = pool.run(self.checkpoint, stages, [[0, 4]], 0)
        self.assertTrue(all(int(value) <= 1 for value in stats["resident_experts"]))

    def test_failure_invalidates_pool_and_new_pool_recovers(self):
        pool = self.pool(2)
        processes = list(pool.processes.values())
        with self.assertRaises((RuntimeError, OSError)):
            pool.run(self.checkpoint, self.stages, [[0, 1]], 0, test_exit=0)
        self.assertTrue(all(process.poll() is not None for process in processes))
        with self.assertRaisesRegex(RuntimeError, "invalid"):
            pool.run(self.checkpoint, self.stages, [[0, 1]], 0)
        recovered, _, _, _ = self.pool(2).run(self.checkpoint, self.stages, [[0, 1]], 0)
        self.assertTrue(np.isfinite(recovered).all())

    def test_content_change_invalidates_and_new_checkpoint_has_new_fingerprint(self):
        pool = self.pool(2)
        first, _, _, _ = pool.run(self.checkpoint, self.stages, [[0, 1]], 0)
        with self.checkpoint.path.joinpath("shard.bin").open("r+b") as stream:
            stream.seek(0)
            stream.write(b"\x80\x3f")
        with self.assertRaisesRegex(ValueError, "changed"):
            pool.run(self.checkpoint, self.stages, [[0, 1]], 0)
        new_fingerprint = CheckpointFingerprint(self.checkpoint)
        self.assertNotEqual(self.fingerprint.digest, new_fingerprint.digest)
        new_pool = PersistentRuntime(self.checkpoint, new_fingerprint, LIBRARY, 2)
        self.pools.append(new_pool)
        changed, _, _, _ = new_pool.run(self.checkpoint, self.stages, [[0, 1]], 0)
        self.assertFalse(np.array_equal(first, changed))

    def test_different_checkpoint_cannot_reuse_pool(self):
        pool = self.pool(2)
        with tempfile.TemporaryDirectory() as directory:
            other = FixtureCheckpoint(directory, scale=2)
            other_fingerprint = CheckpointFingerprint(other)
            self.assertNotEqual(self.fingerprint.digest, other_fingerprint.digest)
            with self.assertRaisesRegex(ValueError, "different checkpoint"):
                pool.run(other, self.stages, [[0, 1]], 0)
            other_pool = PersistentRuntime(other, other_fingerprint, LIBRARY, 2)
            try:
                output, _, stats, _ = other_pool.run(other, self.stages, [[0, 1]], 0)
                self.assertEqual(int(stats["cache_misses"][0]), 2)
                self.assertTrue(np.isfinite(output).all())
            finally:
                other_pool.close()

    def test_worker_rejects_altered_route_and_replayed_request(self):
        worker = Worker(0, 1, LIBRARY, self.checkpoint.path, self.fingerprint.digest, "session")
        payload = self.stages["post_norm"].tobytes() + self.stages["router_logits"].tobytes()
        message = {
            "type": "work", "fingerprint": self.fingerprint.digest, "session": "session",
            "request": 1, "worker": 0, "layer": 0, "tokens": 1, "hidden": 2,
            "intermediate": 2, "experts": 8, "top_k": 2, "routes": [[0, 0, 4]],
            "locations": {}, "data_sha256": hashlib.sha256(payload).hexdigest(),
            "test_exit": False,
        }
        with self.assertRaisesRegex(ValueError, "routing plan"):
            worker.run(message, payload)
        message["request"] = 2
        with self.assertRaisesRegex(ValueError, "request identity"):
            worker.run(message, payload)

    def test_layer_failure_does_not_update_existing_cache(self):
        pool = self.pool(2)
        original_run = pool.run

        def attention(embedding, _weights, _config, positions, valid, cache, _capacity):
            previous = [] if cache is None else cache.positions.tolist()
            all_positions = np.asarray(previous + list(positions), dtype=np.int64)
            keys = np.zeros((len(all_positions), 1, 2), dtype=np.float32)
            state = AttentionCache(keys, keys.copy(), all_positions,
                                   np.ones(len(all_positions), dtype=bool))
            return ({"attention_residual": embedding, "post_norm": self.stages["post_norm"],
                     "router_logits": self.stages["router_logits"]}, {}, state)

        def fail_second_layer(checkpoint, stages, selected, layer, details=False):
            return original_run(checkpoint, stages, selected, layer, details,
                                test_exit=0 if layer == 1 else None)

        with mock.patch("qwen3_layer.embedding_rows",
                        return_value=np.asarray([[1, 2]], dtype=np.float32)), \
             mock.patch("qwen3_layer.attention_forward_cached", side_effect=attention):
            _, _, cache = execute_layers(
                self.checkpoint, None, [[1]], [[0]], [[True]], [0, 1], [{}, {}], 2,
                runtime=pool,
            )
            with mock.patch.object(pool, "run", side_effect=fail_second_layer):
                with self.assertRaises((RuntimeError, OSError)):
                    execute_layers(
                        self.checkpoint, None, [[1]], [[1]], [[True]], [0, 1], [{}, {}], 2,
                        cache, runtime=pool,
                    )
            for states in cache.states:
                self.assertEqual(states[0].positions.tolist(), [0])

    def test_cleanup_keeps_track_of_surviving_worker(self):
        pool = object.__new__(PersistentRuntime)
        process = mock.Mock(pid=123, returncode=None)
        process.wait.side_effect = [
            subprocess.TimeoutExpired("worker", timeout) for timeout in (0.25, 0.5, 2)
        ] + [0]
        pool.processes = {0: process}
        pool.sockets = {}
        with self.assertRaisesRegex(RuntimeError, "123"):
            pool._dispose()
        self.assertIs(pool.processes[0], process)
        pool._dispose()
        self.assertEqual(pool.processes, {})

    def test_rejects_malformed_frames(self):
        good = encode({"type": "result"})
        duplicate = b'{"type":"result","type":"work"}'
        invalid_frames = (
            b"bad", good[:-1], good + b"x",
            HEADER.pack(MAGIC, VERSION + 1, 2, 0) + b"{}",
            HEADER.pack(MAGIC, VERSION, MAX_META + 1, 0),
            HEADER.pack(MAGIC, VERSION, 2, MAX_DATA + 1),
            HEADER.pack(MAGIC, VERSION, len(duplicate), 0) + duplicate,
        )
        for frame in invalid_frames:
            with self.subTest(frame=frame[:32]), self.assertRaises(ValueError):
                decode(frame)


if __name__ == "__main__":
    unittest.main()
