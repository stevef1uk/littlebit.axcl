import unittest
from unittest import mock

import numpy as np

from qwen3_layer import (
    AttentionCache, ModelCache, attention_forward, attention_forward_cached, execute_layer,
    execute_layers, rotary, selected_experts,
)


class LayerTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "hidden_size": 2,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 2,
            "max_position_embeddings": 32,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000,
            "attention_bias": False,
            "rope_scaling": None,
            "use_sliding_window": False,
        }
        identity = np.eye(2, dtype=np.float32)
        self.weights = {
            "input_norm": np.ones(2, dtype=np.float32),
            "post_norm": np.ones(2, dtype=np.float32),
            "q_proj": identity,
            "k_proj": identity,
            "v_proj": identity,
            "o_proj": identity,
            "q_norm": np.ones(2, dtype=np.float32),
            "k_norm": np.ones(2, dtype=np.float32),
            "router": identity,
        }
        self.embeddings = np.asarray([[1, 0], [0, 1]], dtype=np.float32)

    def test_rope_half_rotation(self):
        values = np.asarray([[[1, 2, 3, 4]]], dtype=np.float32)
        result = rotary(values, [1], 10000)
        expected = np.asarray(
            [[[np.cos(1) - 3 * np.sin(1), 2 * np.cos(0.01) - 4 * np.sin(0.01),
               3 * np.cos(1) + np.sin(1), 4 * np.cos(0.01) + 2 * np.sin(0.01)]]],
            dtype=np.float32,
        )
        np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)

    def test_causal_and_padding_mask(self):
        original, _ = attention_forward(
            self.embeddings, self.weights, self.config, [0, 1], [True, True]
        )
        modified = self.embeddings.copy()
        modified[1] = [3, 4]
        changed, _ = attention_forward(modified, self.weights, self.config, [0, 1], [True, True])
        np.testing.assert_array_equal(
            original["attention_output"][0], changed["attention_output"][0]
        )
        masked, _ = attention_forward(
            self.embeddings, self.weights, self.config, [4, 5], [True, False]
        )
        np.testing.assert_allclose(
            masked["attention_context"][1], masked["v_proj"][0], rtol=1e-6, atol=1e-6
        )
        np.testing.assert_array_equal(
            masked["attention_probabilities"][0, 1], np.asarray([1, 0], dtype=np.float32)
        )

    def test_rejects_bad_positions_and_empty_key_set(self):
        with self.assertRaisesRegex(ValueError, "positions"):
            attention_forward(self.embeddings, self.weights, self.config, [1, 1], [True, True])
        with self.assertRaisesRegex(ValueError, "no valid causal key"):
            attention_forward(self.embeddings, self.weights, self.config, [0, 1], [False, True])

    def test_grouped_query_uses_the_correct_kv_head(self):
        config = dict(self.config, hidden_size=4, num_attention_heads=4, num_key_value_heads=2)
        weights = {
            "input_norm": np.ones(4, dtype=np.float32),
            "post_norm": np.ones(4, dtype=np.float32),
            "q_proj": np.zeros((8, 4), dtype=np.float32),
            "k_proj": np.zeros((4, 4), dtype=np.float32),
            "v_proj": np.eye(4, dtype=np.float32),
            "o_proj": np.eye(4, 8, dtype=np.float32),
            "q_norm": np.ones(2, dtype=np.float32),
            "k_norm": np.ones(2, dtype=np.float32),
            "router": np.eye(4, dtype=np.float32),
        }
        embedding = np.asarray([[1, 2, 3, 4]], dtype=np.float32)
        stages, _ = attention_forward(embedding, weights, config, [0], [True])
        value = stages["v_proj"][0]
        np.testing.assert_array_equal(
            stages["attention_context"][0],
            np.asarray([*value[:2], *value[:2], *value[2:], *value[2:]]),
        )

    def test_uniform_position_offset_preserves_attention(self):
        first, _ = attention_forward(
            self.embeddings, self.weights, self.config, [0, 1], [True, True]
        )
        shifted, _ = attention_forward(
            self.embeddings, self.weights, self.config, [17, 18], [True, True]
        )
        np.testing.assert_allclose(
            first["attention_output"], shifted["attention_output"], rtol=1e-6, atol=1e-6
        )

    def test_selects_top_logits_with_stable_ties(self):
        logits = np.asarray([[1, 1, 2], [-3, 5, 0]], dtype=np.float32)
        self.assertEqual(selected_experts(logits, 2), [[2, 0], [1, 2]])

    def test_prefill_and_repeated_decode_match_full_prefix(self):
        inputs = np.asarray([[1, 0], [0, 1], [1, 1], [-1, 2]], dtype=np.float32)
        positions = [9, 10, 11, 12]
        valid = [True, False, True, True]
        full, _ = attention_forward(inputs, self.weights, self.config, positions, valid)
        prefill, _, cache = attention_forward_cached(
            inputs[:2], self.weights, self.config, positions[:2], valid[:2], capacity=4
        )
        outputs = [prefill["attention_output"]]
        for i in range(2, 4):
            part, _, cache = attention_forward_cached(
                inputs[i:i + 1], self.weights, self.config, positions[i:i + 1], valid[i:i + 1],
                cache, 4,
            )
            outputs.append(part["attention_output"])
        np.testing.assert_allclose(np.concatenate(outputs), full["attention_output"], atol=1e-6)
        self.assertEqual(cache.positions.tolist(), positions)
        self.assertEqual(cache.key_valid.tolist(), valid)
        with self.assertRaisesRegex(ValueError, "capacity"):
            attention_forward_cached(inputs[:1], self.weights, self.config, [13], [True], cache, 4)

    def test_single_token_and_invalid_cache(self):
        _, _, cache = attention_forward_cached(
            self.embeddings[:1], self.weights, self.config, [3], [True], capacity=2
        )
        with self.assertRaisesRegex(ValueError, "positions"):
            attention_forward_cached(
                self.embeddings[:1], self.weights, self.config, [3], [True], cache, 2
            )
        bad = AttentionCache(cache.keys[:, :, :1], cache.values, cache.positions, cache.key_valid)
        with self.assertRaisesRegex(ValueError, "cache state"):
            attention_forward_cached(
                self.embeddings[:1], self.weights, self.config, [4], [True], bad, 2
            )
        bad_mask = AttentionCache(cache.keys, cache.values, cache.positions, np.asarray([False]))
        with self.assertRaisesRegex(ValueError, "cache state"):
            attention_forward_cached(
                self.embeddings[:1], self.weights, self.config, [4], [True], bad_mask, 2
            )
        np.testing.assert_array_equal(cache.positions, [3])
        self.assertFalse(cache.keys.flags.writeable)
        self.assertFalse(cache.positions.flags.writeable)

    def test_longer_prefix_with_repeated_single_token_decode(self):
        values = np.arange(32, dtype=np.float32).reshape(16, 2) / np.float32(17)
        positions = np.arange(8, 24)
        valid = np.ones(16, dtype=bool)
        valid[[3, 10]] = False
        full, _ = attention_forward(values, self.weights, self.config, positions, valid)
        first, _, cache = attention_forward_cached(
            values[:5], self.weights, self.config, positions[:5], valid[:5], capacity=16
        )
        outputs = [first["attention_output"]]
        for token in range(5, 16):
            part, _, cache = attention_forward_cached(
                values[token:token + 1], self.weights, self.config,
                positions[token:token + 1], valid[token:token + 1], cache, 16,
            )
            outputs.append(part["attention_output"])
        np.testing.assert_allclose(
            np.concatenate(outputs), full["attention_output"], rtol=1e-6, atol=1e-6
        )

    def test_multi_layer_batch_and_failure_preserve_previous_cache(self):
        checkpoint = mock.Mock()
        checkpoint.config = dict(self.config, num_hidden_layers=3, num_experts_per_tok=1)
        weights = [self.weights, dict(self.weights, o_proj=2 * self.weights["o_proj"])]

        def fake_embedding(_checkpoint, tokens):
            return np.asarray([[float(token), 1] for token in tokens], dtype=np.float32)

        def fake_worker(_driver, _checkpoint, stages, selected, **kwargs):
            return stages["post_norm"] * np.float32(kwargs["layer"] + 1), {}, {}, [1, 0, 0, 0]

        with mock.patch("qwen3_layer.embedding_rows", side_effect=fake_embedding), \
             mock.patch("qwen3_layer.worker_run", side_effect=fake_worker) as worker:
            output, records, cache = execute_layers(
                checkpoint, None, [[1, 2], [3, 4]], [[5, 6], [8, 9]],
                [[True, True], [True, False]], [0, 1], weights, 3,
            )
            self.assertEqual(output.shape, (2, 2, 2))
            self.assertEqual([call.kwargs["layer"] for call in worker.call_args_list], [0, 0, 1, 1])
            self.assertEqual(len(records), 2)
            decoded, _, _ = execute_layers(
                checkpoint, None, [[5], [6]], [[7], [10]], [[True], [True]],
                [0, 1], weights, 3, cache,
            )
            full, _, _ = execute_layers(
                checkpoint, None, [[1, 2, 5], [3, 4, 6]], [[5, 6, 7], [8, 9, 10]],
                [[True, True, True], [True, False, True]], [0, 1], weights, 3,
            )
            np.testing.assert_allclose(decoded, full[:, -1:, :], rtol=1e-6, atol=1e-6)
            calls = 0

            def failing_worker(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 3:
                    raise RuntimeError("worker failed")
                return fake_worker(*args, **kwargs)

            worker.side_effect = failing_worker
            with self.assertRaisesRegex(RuntimeError, "worker failed"):
                execute_layers(
                    checkpoint, None, [[5], [6]], [[7], [10]], [[True], [True]],
                    [0, 1], weights, 3, cache,
                )
            self.assertEqual(cache.states[0][0].positions.tolist(), [5, 6])
            bad = ModelCache(cache.layers, cache.capacity, (cache.states[0], cache.states[0][:1]))
            with self.assertRaisesRegex(ValueError, "model cache"):
                execute_layers(
                    checkpoint, None, [[5], [6]], [[7], [10]], [[True], [True]],
                    [0, 1], weights, 3, bad,
                )

    def test_layer_execution_adds_expert_residual(self):
        checkpoint = mock.Mock()
        checkpoint.config = {"num_experts_per_tok": 1}
        stages = {
            "attention_residual": np.asarray([[1, 2]], dtype=np.float32),
            "router_logits": np.asarray([[0, 1]], dtype=np.float32),
        }
        expert = np.asarray([[3, 4]], dtype=np.float32)
        with mock.patch("qwen3_layer.embedding_rows", return_value=self.embeddings[:1]), \
             mock.patch("qwen3_layer.attention_forward", return_value=(stages, {})), \
             mock.patch("qwen3_layer.worker_run", return_value=(expert, {}, {}, [0, 1, 0, 0])):
            output, _stages, selected, _routes, _fields, counts, _timings = execute_layer(
                checkpoint, mock.Mock(), [3], [0], [True], {}
            )
        np.testing.assert_array_equal(output, [[4, 6]])
        self.assertEqual(selected, [[1]])
        self.assertEqual(counts, [0, 1, 0, 0])


if __name__ == "__main__":
    unittest.main()
