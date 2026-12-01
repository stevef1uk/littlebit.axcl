import ctypes
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/cpu_layers_int4"

HIDDEN = 5120
INTERMEDIATE = 13824
Q_HEADS = 40
KV_HEADS = 8
HEAD_DIM = 128
KV_DIM = KV_HEADS * HEAD_DIM
Q_PER_KV = Q_HEADS // KV_HEADS
EPSILON = 1e-6
ROPE_THETA = 1_000_000.0
BLOCK_BYTES = 20


class CPUTransformerINT4:
    """One conventional Qwen transformer layer using resident INT4 weights."""

    def __init__(self, layer, max_positions=1023, threads=2):
        if not 42 <= layer < 48:
            raise ValueError(f"CPU export only contains layers 42..47: {layer}")
        if max_positions <= 0:
            raise ValueError("max_positions must be positive")

        self.layer = layer
        self.max_positions = max_positions
        self.threads = threads
        self.path = MODEL / f"layer_{layer}"
        self.metadata = self._load_metadata()
        self.weights = {
            name: self._load_matrix(name, shape)
            for name, shape in (
                ("q_proj", (HIDDEN, HIDDEN)),
                ("k_proj", (KV_DIM, HIDDEN)),
                ("v_proj", (KV_DIM, HIDDEN)),
                ("o_proj", (HIDDEN, HIDDEN)),
                ("gate_proj", (INTERMEDIATE, HIDDEN)),
                ("up_proj", (INTERMEDIATE, HIDDEN)),
                ("down_proj", (HIDDEN, INTERMEDIATE)),
            )
        }
        self.input_norm = self._load_vector("input_layernorm_weight.bin")
        self.post_norm = self._load_vector(
            "post_attention_layernorm_weight.bin"
        )
        self.q_bias = self._load_vector("self_attn_q_proj_bias.bin")
        self.k_bias = self._load_vector("self_attn_k_proj_bias.bin")
        self.v_bias = self._load_vector("self_attn_v_proj_bias.bin")

        self.lib = ctypes.CDLL(str(ROOT / "runtime/libcpu_matvec_int4.so"))
        self.lib.int4_matvec.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.lib.int4_matvec.restype = None

        self.inv_freq = (
            1.0 / ROPE_THETA ** (
                np.arange(0, HEAD_DIM, 2, dtype=np.float32) / HEAD_DIM
            )
        ).astype(np.float32)
        self.k_cache = np.zeros(
            (KV_HEADS, max_positions, HEAD_DIM), dtype=np.float32
        )
        self.v_cache = np.zeros_like(self.k_cache)
        self.position = 0

    def _load_metadata(self):
        metadata = json.loads((self.path / "metadata.json").read_text())
        if metadata.get("block_size") != 32:
            raise ValueError("Unsupported INT4 block size")
        if metadata.get("block_bytes") != BLOCK_BYTES:
            raise ValueError("Unsupported INT4 block layout")
        if metadata.get("packing") != "low_first16_high_second16":
            raise ValueError("Unsupported INT4 packing")
        return metadata

    def _load_matrix(self, name, shape):
        path = self.path / f"{name}.bin"
        blocks = shape[1] // 32
        expected = shape[0] * blocks * BLOCK_BYTES
        if path.stat().st_size != expected:
            raise ValueError(
                f"{path}: expected {expected} bytes, got {path.stat().st_size}"
            )
        return np.memmap(path, mode="r", dtype=np.uint8, shape=(expected,))

    def _load_vector(self, name):
        vector = np.fromfile(self.path / name, dtype="<f4")
        expected = HIDDEN if "q_proj" not in name and "k_proj" not in name \
            and "v_proj" not in name else (
                KV_DIM if name.startswith("self_attn_") and
                not name.startswith("self_attn_q") else HIDDEN
            )
        if vector.shape != (expected,):
            raise ValueError(f"{name}: expected {(expected,)}, got {vector.shape}")
        return vector

    @staticmethod
    def _rms_norm(x, weight):
        x = np.asarray(x, dtype=np.float32)
        return x * (1.0 / np.sqrt(np.mean(x * x) + EPSILON)) * weight

    def _matvec(self, weights, x, out_features, in_features):
        x = np.ascontiguousarray(x, dtype=np.float32).reshape(in_features)
        output = np.empty(out_features, dtype=np.float32)
        self.lib.int4_matvec(
            weights.ctypes.data, x.ctypes.data, output.ctypes.data,
            in_features, out_features, self.threads
        )
        if not np.isfinite(output).all():
            raise FloatingPointError(f"layer {self.layer} produced nonfinite matvec")
        return output

    def _rope(self, values, position):
        angles = position * self.inv_freq
        cos = np.cos(angles).astype(np.float32)
        sin = np.sin(angles).astype(np.float32)
        first = values[..., : HEAD_DIM // 2].copy()
        second = values[..., HEAD_DIM // 2 :].copy()
        values[..., : HEAD_DIM // 2] = first * cos - second * sin
        values[..., HEAD_DIM // 2 :] = first * sin + second * cos
        return values

    def reset(self):
        self.k_cache.fill(0)
        self.v_cache.fill(0)
        self.position = 0

    def step(self, hidden):
        if self.position >= self.max_positions:
            raise RuntimeError(f"layer {self.layer} KV capacity reached")
        residual = np.asarray(hidden, dtype=np.float32).reshape(HIDDEN)
        normed = self._rms_norm(residual, self.input_norm)

        q = self._matvec(
            self.weights["q_proj"], normed, HIDDEN, HIDDEN
        ) + self.q_bias
        k = self._matvec(
            self.weights["k_proj"], normed, KV_DIM, HIDDEN
        ) + self.k_bias
        v = self._matvec(
            self.weights["v_proj"], normed, KV_DIM, HIDDEN
        ) + self.v_bias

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
        output = self._matvec(
            self.weights["o_proj"], attended, HIDDEN, HIDDEN
        )
        residual = residual + output

        normed = self._rms_norm(residual, self.post_norm)
        gate = self._matvec(
            self.weights["gate_proj"], normed, INTERMEDIATE, HIDDEN
        )
        up = self._matvec(
            self.weights["up_proj"], normed, INTERMEDIATE, HIDDEN
        )
        silu = gate / (1.0 + np.exp(-np.clip(gate, -80.0, 80.0)))
        mlp = self._matvec(
            self.weights["down_proj"], silu * up, HIDDEN, INTERMEDIATE
        )
        self.position += 1
        result = residual + mlp
        if not np.isfinite(result).all():
            raise FloatingPointError(f"layer {self.layer} produced nonfinite output")
        return result

    def prefill(self, hidden):
        values = np.asarray(hidden, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != HIDDEN:
            raise ValueError(f"expected [tokens, {HIDDEN}], got {values.shape}")
        if values.shape[0] > self.max_positions:
            raise ValueError("prefill exceeds KV capacity")
        return np.stack([self.step(token) for token in values], axis=0)
