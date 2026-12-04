"""M23 isolated layer-47 LittleBit integration for the persistent-KV runtime."""

import time
from types import MethodType

import numpy as np

from runtime.compact_mlp_physical import CompactMLPPhysical
from runtime.cpu_transformer_int4 import (
    HIDDEN,
    HEAD_DIM,
    KV_DIM,
    KV_HEADS,
    Q_HEADS,
)
from runtime.qwen14b_hybrid_persistent_kv import PersistentHybrid


def _littlebit_step(layer, hidden):
    if layer.position >= layer.max_positions:
        raise RuntimeError(f"layer {layer.layer} KV capacity reached")
    residual = np.asarray(hidden, dtype=np.float32).reshape(HIDDEN)
    normed = layer._rms_norm(residual, layer.input_norm)

    q = layer._matvec(
        layer.weights["q_proj"], normed, HIDDEN, HIDDEN
    ) + layer.q_bias
    k = layer._matvec(
        layer.weights["k_proj"], normed, KV_DIM, HIDDEN
    ) + layer.k_bias
    v = layer._matvec(
        layer.weights["v_proj"], normed, KV_DIM, HIDDEN
    ) + layer.v_bias

    q = layer._rope(q.reshape(Q_HEADS, HEAD_DIM), layer.position)
    k = layer._rope(k.reshape(KV_HEADS, HEAD_DIM), layer.position)
    v = v.reshape(KV_HEADS, HEAD_DIM)
    layer.k_cache[:, layer.position, :] = k
    layer.v_cache[:, layer.position, :] = v

    keys = layer.k_cache[:, : layer.position + 1, :]
    values = layer.v_cache[:, : layer.position + 1, :]
    query_groups = q.reshape(KV_HEADS, Q_HEADS // KV_HEADS, HEAD_DIM)
    scores = np.einsum("hqd,hpd->hqp", query_groups, keys)
    scores *= np.float32(1.0 / np.sqrt(HEAD_DIM))
    scores -= np.max(scores, axis=-1, keepdims=True)
    probabilities = np.exp(scores)
    probabilities /= np.sum(probabilities, axis=-1, keepdims=True)
    attended = np.einsum("hqp,hpd->hqd", probabilities, values)
    attended = attended.reshape(HIDDEN)
    output = layer._matvec(
        layer.weights["o_proj"], attended, HIDDEN, HIDDEN
    )
    residual = residual + output

    normed = layer._rms_norm(residual, layer.post_norm)
    started = time.perf_counter()
    mlp = layer.compact.forward(normed)
    layer.compact_mlp_timings_ms.append(
        (time.perf_counter() - started) * 1000.0
    )
    layer.position += 1
    result = residual + mlp
    if not np.isfinite(result).all():
        raise FloatingPointError(f"layer {layer.layer} produced nonfinite output")
    return result


class M23PersistentHybrid(PersistentHybrid):
    """Persistent-KV baseline with only CPU layer 47 MLP replaced."""

    def __init__(
        self,
        compact_dir,
        graph_dir,
        graph_calibration,
        down_library,
        threads=2,
    ):
        super().__init__(threads=threads)
        self.compact = None
        self.compact_layer = self.cpu[-1]
        self.compact_dir = compact_dir
        self.graph_dir = graph_dir
        self.graph_calibration = graph_calibration
        self.down_library = down_library
        self.compact_threads = threads

    def load_npu(self):
        super().load_npu()
        self.compact = CompactMLPPhysical(
            self.graph_dir,
            self.down_library,
            self.graph_calibration,
            threads=self.compact_threads,
        )
        self.compact.load_layer(self.compact_dir)
        self.compact.set_down_kernel(self.down_library)
        self.compact_layer.compact = self.compact
        self.compact_layer.compact_mlp_timings_ms = []
        self.compact_layer.step = MethodType(
            _littlebit_step, self.compact_layer
        )

    def close(self):
        if self.compact is not None:
            self.compact.close()
            self.compact = None
        super().close()
