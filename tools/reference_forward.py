#!/usr/bin/env python3
"""Independent NumPy Qwen2 reference for the 0.5B CPU backend check.

Reads the original BF16 safetensors directly (no torch/transformers) and
runs a full causal forward in float32. Compares the resulting next-token
logits / greedy token against the INT4 C++ engine output.

This intentionally does NOT mirror INT4 quantization: it is a fidelity
check that the C++ pipeline is a correct transformer, within the expected
gap introduced by 4-bit weights.
"""

import argparse
import json
import math
import struct
import sys

import numpy as np


def read_safetensors(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        base = 8 + n
        f.seek(0, 2)
        end = f.tell()
        f.seek(base)
        data = f.read(end - base)
    return header, data


class Tensors:
    def __init__(self, path):
        self.header, self.data = read_safetensors(path)
        self.cache = {}

    def get(self, name):
        if name in self.cache:
            return self.cache[name]
        if name not in self.header:
            raise KeyError(name)
        info = self.header[name]
        b, e = info["data_offsets"]
        raw = self.data[b:e]
        shape = info["shape"]
        dtype = info["dtype"]
        if dtype == "BF16":
            u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            arr = u.view(np.float32).reshape(shape)
        elif dtype == "F32":
            arr = np.frombuffer(raw, dtype="<f4").reshape(shape)
        elif dtype == "F16":
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
        else:
            raise ValueError(f"unsupported dtype {dtype} for {name}")
        self.cache[name] = arr
        return arr


def rms_norm(x, w, eps):
    return (x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)) * w


def rope(x, inv_freq):
    # x: [L, heads, head_dim]; interleaved-half rotation.
    L, _, D = x.shape
    pos = np.arange(L)
    ang = np.outer(pos, inv_freq)  # [L, D/2]
    cos = np.cos(ang).astype(np.float32)[:, None, :]
    sin = np.sin(ang).astype(np.float32)[:, None, :]
    x1 = x[..., : D // 2]
    x2 = x[..., D // 2 :]
    return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


class Reference:
    def __init__(self, config_path, safetensors_path):
        with open(config_path) as f:
            c = json.load(f)
        self.hidden = c["hidden_size"]
        self.inter = c["intermediate_size"]
        self.nlayers = c["num_hidden_layers"]
        self.qh = c["num_attention_heads"]
        self.kvh = c["num_key_value_heads"]
        self.head_dim = self.hidden // self.qh
        self.vocab = c["vocab_size"]
        self.eps = c["rms_norm_eps"]
        self.theta = c["rope_theta"]
        self.q_per_kv = self.qh // self.kvh
        self.t = Tensors(safetensors_path)
        self.inv_freq = (1.0 / (self.theta ** (np.arange(0, self.head_dim, 2) / self.head_dim))).astype(np.float32)

    def weights(self, l):
        p = f"model.layers.{l}."
        g = self.t.get
        return {
            "q": g(p + "self_attn.q_proj.weight"),
            "qb": g(p + "self_attn.q_proj.bias"),
            "k": g(p + "self_attn.k_proj.weight"),
            "kb": g(p + "self_attn.k_proj.bias"),
            "v": g(p + "self_attn.v_proj.weight"),
            "vb": g(p + "self_attn.v_proj.bias"),
            "o": g(p + "self_attn.o_proj.weight"),
            "in": g(p + "input_layernorm.weight"),
            "post": g(p + "post_attention_layernorm.weight"),
            "gate": g(p + "mlp.gate_proj.weight"),
            "up": g(p + "mlp.up_proj.weight"),
            "down": g(p + "mlp.down_proj.weight"),
        }

    def forward(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        L = ids.shape[0]
        x = self.t.get("model.embed_tokens.weight")[ids].astype(np.float32)
        scale = 1.0 / math.sqrt(self.head_dim)

        for l in range(self.nlayers):
            w = self.weights(l)
            h = rms_norm(x, w["in"], self.eps)

            q = (h @ w["q"].T + w["qb"]).reshape(L, self.qh, self.head_dim)
            k = (h @ w["k"].T + w["kb"]).reshape(L, self.kvh, self.head_dim)
            v = (h @ w["v"].T + w["vb"]).reshape(L, self.kvh, self.head_dim)

            q = rope(q, self.inv_freq)
            k = rope(k, self.inv_freq)

            k = np.repeat(k, self.q_per_kv, axis=1)
            v = np.repeat(v, self.q_per_kv, axis=1)

            scores = np.einsum("ihd,jhd->hij", q, k, optimize=True) * scale
            mask = np.triu(np.ones((L, L), dtype=bool), k=1)
            scores = np.where(mask[None, :, :], -np.inf, scores)
            scores = scores - scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / probs.sum(axis=-1, keepdims=True)

            attn = np.einsum("hij,jhd->ihd", probs, v, optimize=True)
            attn = attn.reshape(L, self.hidden)
            x = x + attn @ w["o"].T

            h = rms_norm(x, w["post"], self.eps)
            gate = h @ w["gate"].T
            up = h @ w["up"].T
            act = (gate / (1.0 + np.exp(-gate))) * up
            x = x + act @ w["down"].T

        x = rms_norm(x, self.t.get("model.norm.weight"), self.eps)
        logits = x @ self.t.get("model.embed_tokens.weight").T
        return logits

    def greedy(self, ids, n):
        seq = list(ids)
        out = []
        for _ in range(n):
            logits = self.forward(seq)[-1]
            tok = int(np.argmax(logits))
            out.append(tok)
            seq.append(tok)
        return out


def cosine(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--safetensors", required=True)
    p.add_argument("--tokens", required=True)
    p.add_argument("--gen", type=int, default=0)
    p.add_argument("--cpp-logits", default="")
    p.add_argument("--cpp-next", type=int, default=None)
    args = p.parse_args()

    ids = [int(x) for x in args.tokens.split(",") if x]
    ref = Reference(args.config, args.safetensors)
    logits = ref.forward(ids)[-1]

    top5 = np.argsort(-logits)[:5].tolist()
    print(f"ref_next {top5[0]}")
    print(f"ref_top5 {' '.join(map(str, top5))}")

    if args.cpp_logits:
        cpp = np.fromfile(args.cpp_logits, dtype="<f4")
        assert cpp.shape[0] == logits.shape[0], (cpp.shape, logits.shape)
        cpp_top5 = np.argsort(-cpp)[:5].tolist()
        print(f"cpp_top5 {' '.join(map(str, cpp_top5))}")
        print(f"cosine {cosine(cpp, logits):.6f}")
        print(f"top5_overlap {len(set(cpp_top5) & set(top5))}/5")
        print(f"cpp_top1_matches_ref {int(cpp_top5[0] == top5[0])}")

    if args.cpp_next is not None:
        print(f"cpp_top1_is_ref_next {int(args.cpp_next == top5[0])}")

    if args.gen > 0:
        seq = ref.greedy(ids, args.gen)
        print(f"ref_greedy {' '.join(map(str, seq))}")


if __name__ == "__main__":
    sys.exit(main())
