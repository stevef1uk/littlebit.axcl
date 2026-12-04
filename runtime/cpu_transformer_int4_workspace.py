import ctypes
import time

import numpy as np

from runtime.cpu_transformer_int4 import (
    BLOCK_BYTES,
    EPSILON,
    HEAD_DIM,
    HIDDEN,
    INTERMEDIATE,
    KV_DIM,
    KV_HEADS,
    MODEL,
    Q_HEADS,
    Q_PER_KV,
    ROPE_THETA,
    CPUTransformerINT4,
)


class CPUTransformerINT4Workspace(CPUTransformerINT4):
    """Experimental CPU layer with reusable INT8 quantization workspaces."""

    def __init__(self, layer, max_positions=1023, threads=2):
        super().__init__(layer, max_positions=max_positions, threads=threads)
        self._lib = ctypes.CDLL(
            str(MODEL.parent.parent / "runtime/libcpu_matvec_int4_workspace.so")
        )
        self._lib.int4_matvec_workspace.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.int4_matvec_workspace.restype = None
        self._quantized = np.empty(HIDDEN, dtype=np.int8)
        self._scales = np.empty(HIDDEN // 32, dtype=np.float32)
        self._outputs = {
            "q_proj": np.empty(HIDDEN, dtype=np.float32),
            "k_proj": np.empty(KV_DIM, dtype=np.float32),
            "v_proj": np.empty(KV_DIM, dtype=np.float32),
            "o_proj": np.empty(HIDDEN, dtype=np.float32),
            "gate_proj": np.empty(INTERMEDIATE, dtype=np.float32),
            "up_proj": np.empty(INTERMEDIATE, dtype=np.float32),
            "down_proj": np.empty(HIDDEN, dtype=np.float32),
        }
        self.last_timing_ms = {}
        self.total_timing_ms = {
            "attention_ms": 0.0,
            "mlp_ms": 0.0,
            "matvec_ms": 0.0,
            "attention_matvec_ms": 0.0,
            "mlp_matvec_ms": 0.0,
        }

    def _matvec(self, weights, x, out_features, in_features, name=None):
        x = np.asarray(x, dtype=np.float32).reshape(in_features)
        if not x.flags.c_contiguous:
            x = np.ascontiguousarray(x)
        if in_features > self._quantized.size:
            self._quantized = np.empty(in_features, dtype=np.int8)
            self._scales = np.empty(in_features // 32, dtype=np.float32)
        output = self._outputs[name] if name else np.empty(out_features, dtype=np.float32)
        started = time.perf_counter()
        self._lib.int4_matvec_workspace(
            weights.ctypes.data, x.ctypes.data, output.ctypes.data,
            self._quantized.ctypes.data, self._scales.ctypes.data,
            in_features, out_features, self.threads,
        )
        elapsed = (time.perf_counter() - started) * 1000.0
        self.last_timing_ms["matvec_ms"] = (
            self.last_timing_ms.get("matvec_ms", 0.0) + elapsed
        )
        if not np.isfinite(output).all():
            raise FloatingPointError(f"layer {self.layer} produced nonfinite matvec")
        return output

    def step(self, hidden):
        if self.position >= self.max_positions:
            raise RuntimeError(f"layer {self.layer} KV capacity reached")
        self.last_timing_ms = {}
        residual = np.asarray(hidden, dtype=np.float32).reshape(HIDDEN)

        attention_started = time.perf_counter()
        normed = self._rms_norm(residual, self.input_norm)
        q = self._matvec(self.weights["q_proj"], normed, HIDDEN, HIDDEN, "q_proj") + self.q_bias
        k = self._matvec(self.weights["k_proj"], normed, KV_DIM, HIDDEN, "k_proj") + self.k_bias
        v = self._matvec(self.weights["v_proj"], normed, KV_DIM, HIDDEN, "v_proj") + self.v_bias
        q = self._rope(q.reshape(Q_HEADS, HEAD_DIM), self.position)
        k = self._rope(k.reshape(KV_HEADS, HEAD_DIM), self.position)
        v = v.reshape(KV_HEADS, HEAD_DIM)
        self.k_cache[:, self.position, :] = k
        self.v_cache[:, self.position, :] = v
        keys = self.k_cache[:, : self.position + 1, :]
        values = self.v_cache[:, : self.position + 1, :]
        query_groups = q.reshape(KV_HEADS, Q_PER_KV, HEAD_DIM)
        scores = np.einsum("hqd,hpd->hqp", query_groups, keys)
        scores *= np.float32(1.0 / np.sqrt(HEAD_DIM))
        scores -= np.max(scores, axis=-1, keepdims=True)
        probabilities = np.exp(scores)
        probabilities /= np.sum(probabilities, axis=-1, keepdims=True)
        attended = np.einsum("hqp,hpd->hqd", probabilities, values)
        attended = attended.reshape(HIDDEN)
        output = self._matvec(self.weights["o_proj"], attended, HIDDEN, HIDDEN, "o_proj")
        residual = residual + output
        attention_ms = (time.perf_counter() - attention_started) * 1000.0
        attention_matvec_ms = self.last_timing_ms.get("matvec_ms", 0.0)

        mlp_started = time.perf_counter()
        normed = self._rms_norm(residual, self.post_norm)
        gate = self._matvec(self.weights["gate_proj"], normed, INTERMEDIATE, HIDDEN, "gate_proj")
        up = self._matvec(self.weights["up_proj"], normed, INTERMEDIATE, HIDDEN, "up_proj")
        silu = gate / (1.0 + np.exp(-np.clip(gate, -80.0, 80.0)))
        mlp = self._matvec(self.weights["down_proj"], silu * up, HIDDEN, INTERMEDIATE, "down_proj")
        self.position += 1
        result = residual + mlp
        mlp_ms = (time.perf_counter() - mlp_started) * 1000.0
        self.last_timing_ms.update({
            "attention_ms": attention_ms,
            "mlp_ms": mlp_ms,
            "attention_matvec_ms": attention_matvec_ms,
        })
        self.last_timing_ms["mlp_matvec_ms"] = (
            self.last_timing_ms["matvec_ms"]
            - attention_matvec_ms
        )
        for key, value in self.last_timing_ms.items():
            self.total_timing_ms[key] += value
        if not np.isfinite(result).all():
            raise FloatingPointError(f"layer {self.layer} produced nonfinite output")
        return result
