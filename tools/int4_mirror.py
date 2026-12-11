#!/usr/bin/env python3
"""Mirror the INT4 shard math in NumPy and compare against C++ logits.

Loads the exported Block shards directly, reconstructs f32 weights, and
optionally applies the same per-32-block int8 activation quantization the
C++ kernels use. This isolates implementation fidelity from the inherent
4-bit weight quantization error.
"""

import argparse
import json
import math
import struct

import numpy as np

BLOCK_DTYPE = np.dtype([("scale", "<f4"), ("q", "u1", (16,))])


def load_int4(path, rows, cols):
    raw = np.fromfile(path, dtype=np.uint8)
    nblocks = rows * (cols // 32)
    assert raw.size == nblocks * 20, (path, raw.size, nblocks * 20)
    blk = raw.view(BLOCK_DTYPE).reshape(nblocks)
    q = blk["q"]
    lo = (q & 0x0F).astype(np.int16) - 8
    hi = (q >> 4).astype(np.int16) - 8
    vals = np.concatenate([lo, hi], axis=1).astype(np.float32)
    vals *= blk["scale"][:, None]
    return vals.reshape(rows, cols)


def load_bf16(path, rows, cols):
    raw = np.fromfile(path, dtype="<u2")
    assert raw.size == rows * cols, (raw.size, rows * cols)
    u = raw.astype(np.uint32) << 16
    return u.view(np.float32).reshape(rows, cols)


def load_f32(path, n):
    a = np.fromfile(path, dtype="<f4")
    assert a.size == n, (a.size, n)
    return a


def quant_act(x):
    # x: [..., cols]; per-32-block symmetric int8, mirroring C++.
    shp = x.shape
    flat = x.reshape(-1, shp[-1])
    blocks = flat.reshape(flat.shape[0], -1, 32)
    amax = np.abs(blocks).max(axis=-1, keepdims=True)
    scale = np.maximum(amax / 127.0, 1e-12)
    q = np.clip(np.rint(blocks / scale), -127, 127)
    return (q * scale).reshape(shp).astype(np.float32)


class Mirror:
    def __init__(self, cfg, model_dir, act_quant):
        self.cfg = cfg
        self.dir = model_dir
        self.act_quant = act_quant
        self.embed = load_bf16(model_dir + "/embed_tokens_bf16.bin",
                               cfg["vocab_size"], cfg["hidden_size"])
        self.final_norm = load_f32(model_dir + "/norm_fp32.bin", cfg["hidden_size"])
        self.lm_head = load_int4(model_dir + "/lm_head_int4.bin",
                                 cfg["vocab_size"], cfg["hidden_size"])
        self.qh = cfg["num_attention_heads"]
        self.kvh = cfg["num_key_value_heads"]
        self.hidden = cfg["hidden_size"]
        self.head_dim = self.hidden // self.qh
        self.q_per_kv = self.qh // self.kvh
        self.eps = cfg["rms_norm_eps"]
        self.theta = cfg["rope_theta"]
        self.inv_freq = (1.0 / (self.theta ** (np.arange(0, self.head_dim, 2) / self.head_dim))).astype(np.float32)
        self._layer_cache = {}

    def _mm(self, x, w):
        if self.act_quant:
            x = quant_act(x)
        return x @ w.T

    def layer(self, l):
        if l in self._layer_cache:
            return self._layer_cache[l]
        p = self.dir + f"/layer_{l}/"
        H, I = self.hidden, self.cfg["intermediate_size"]
        QD = self.qh * self.head_dim
        KD = self.kvh * self.head_dim
        w = {
            "q": load_int4(p + "q_proj.bin", QD, H),
            "k": load_int4(p + "k_proj.bin", KD, H),
            "v": load_int4(p + "v_proj.bin", KD, H),
            "o": load_int4(p + "o_proj.bin", H, H),
            "gate": load_int4(p + "gate_proj.bin", I, H),
            "up": load_int4(p + "up_proj.bin", I, H),
            "down": load_int4(p + "down_proj.bin", H, I),
            "qb": load_f32(p + "self_attn_q_proj_bias.bin", QD),
            "kb": load_f32(p + "self_attn_k_proj_bias.bin", KD),
            "vb": load_f32(p + "self_attn_v_proj_bias.bin", KD),
            "in": load_f32(p + "input_layernorm_weight.bin", H),
            "post": load_f32(p + "post_attention_layernorm_weight.bin", H),
        }
        self._layer_cache[l] = w
        return w

    def rms(self, x, w):
        return (x / np.sqrt((x * x).mean(-1, keepdims=True) + self.eps)) * w

    def rope(self, x):
        L, _, D = x.shape
        ang = np.outer(np.arange(L), self.inv_freq)
        cos = np.cos(ang).astype(np.float32)[:, None, :]
        sin = np.sin(ang).astype(np.float32)[:, None, :]
        x1, x2 = x[..., : D // 2], x[..., D // 2 :]
        return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)

    def forward(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        L = ids.shape[0]
        x = self.embed[ids].astype(np.float32)
        scale = 1.0 / math.sqrt(self.head_dim)
        for l in range(self.cfg["num_hidden_layers"]):
            w = self.layer(l)
            h = self.rms(x, w["in"])
            q = (self._mm(h, w["q"]) + w["qb"]).reshape(L, self.qh, self.head_dim)
            k = (self._mm(h, w["k"]) + w["kb"]).reshape(L, self.kvh, self.head_dim)
            v = (self._mm(h, w["v"]) + w["vb"]).reshape(L, self.kvh, self.head_dim)
            q = self.rope(q)
            k = self.rope(k)
            k = np.repeat(k, self.q_per_kv, axis=1)
            v = np.repeat(v, self.q_per_kv, axis=1)
            scores = np.einsum("ihd,jhd->hij", q, k, optimize=True) * scale
            mask = np.triu(np.ones((L, L), dtype=bool), k=1)
            scores = np.where(mask[None], -np.inf, scores)
            scores = scores - scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / probs.sum(axis=-1, keepdims=True)
            attn = np.einsum("hij,jhd->ihd", probs, v, optimize=True).reshape(L, self.hidden)
            x = x + self._mm(attn, w["o"])
            h = self.rms(x, w["post"])
            gate = self._mm(h, w["gate"])
            up = self._mm(h, w["up"])
            act = (gate / (1.0 + np.exp(-gate))) * up
            x = x + self._mm(act, w["down"])
        x = self.rms(x, self.final_norm)
        return self._mm(x, self.lm_head)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--tokens", required=True)
    p.add_argument("--cpp-logits", required=True)
    p.add_argument("--act-quant", action="store_true")
    args = p.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    ids = [int(x) for x in args.tokens.split(",") if x]
    m = Mirror(cfg, args.model_dir, args.act_quant)
    logits = m.forward(ids)[-1]

    cpp = np.fromfile(args.cpp_logits, dtype="<f4")
    a = cpp.astype(np.float64)
    b = logits.astype(np.float64)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    diff = float(np.abs(a - b).max())
    scale = float(np.abs(b).max())
    t5 = lambda z: np.argsort(-z)[:5].tolist()
    print(f"act_quant {args.act_quant}")
    print(f"cosine {cos:.7f}")
    print(f"max_abs_diff {diff:.6f} (ref max |logit| {scale:.3f})")
    print(f"top5_mirror {' '.join(map(str, t5(logits)))}")
    print(f"top5_cpp    {' '.join(map(str, t5(cpp)))}")


if __name__ == "__main__":
    main()
