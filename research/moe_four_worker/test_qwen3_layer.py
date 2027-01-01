import unittest
from unittest import mock

import numpy as np

from qwen3_layer import attention_forward, execute_layer, rotary, selected_experts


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
