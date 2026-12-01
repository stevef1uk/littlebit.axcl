import atexit
import gc
import json
import re
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import axengine as axe
import ml_dtypes
import numpy as np
from axengine import _axclrt
from transformers import AutoTokenizer

from runtime.cpu_head_int4 import CPUHeadINT4
from runtime.cpu_transformer_int4 import (
    CPUTransformerINT4,
    HEAD_DIM,
    HIDDEN,
    INTERMEDIATE,
    KV_DIM,
    KV_HEADS,
    Q_HEADS,
    Q_PER_KV,
)


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/qwen_coder_14b_s4_ctx1024"
RESULTS = ROOT / "benchmarks"
RESIDENT_LAYERS = 42
LAYERS = 48
KV_LEN = 1023
PREFILL = 128
VOCAB = 152064
BF16 = ml_dtypes.bfloat16
PROVIDERS = ["AXCLRTExecutionProvider"]
PROMPT = (
    "Write a Python function add_numbers(a, b) "
    "that returns their sum. Output only code."
)

_axclrt.AXCLRTSession.__del__ = lambda self: None


def close_model(session):
    inner = session._sess
    inner._unload()
    if inner in _axclrt._all_model_instances:
        _axclrt._all_model_instances.remove(inner)


class TimedSession:
    """Direct AXCL timing of input copies, execution, and output copies."""

    def __init__(self, session):
        self.session = session
        self.s = session._sess
        self.lib = _axclrt.axclrt_lib
        self.ffi = _axclrt.axclrt_cffi

    def _check(self, ret, operation):
        if ret != 0:
            raise RuntimeError(f"{operation} failed: 0x{ret:08x}")

    def run(self, feed, group):
        self._check(
            self.lib.axclrtSetCurrentContext(self.s._thread_context[0]),
            "SetCurrentContext",
        )
        inputs = self.s.get_inputs(group)
        outputs = self.s.get_outputs(group)
        input_by_name = {meta.name: (index, meta) for index, meta in enumerate(inputs)}
        output_ptr = self.ffi.new("void **")
        output_size = self.ffi.new("uint64_t *")
        h2d_seconds = 0.0
        h2d_bytes = 0
        for name, value in feed.items():
            if name not in input_by_name:
                raise KeyError(name)
            index, meta = input_by_name[name]
            value = np.ascontiguousarray(value)
            if list(value.shape) != list(meta.shape) or value.dtype != meta.dtype:
                raise ValueError(f"{name}: expected {meta.shape}/{meta.dtype}")
            self._check(
                self.lib.axclrtEngineGetInputBufferByIndex(
                    self.s._io[0], index, output_ptr, output_size
                ),
                f"GetInputBuffer({name})",
            )
            if value.nbytes > output_size[0]:
                raise ValueError(f"{name}: {value.nbytes} > {output_size[0]}")
            started = time.perf_counter()
            self._check(
                self.lib.axclrtMemcpy(
                    output_ptr[0],
                    self.ffi.cast("void *", value.ctypes.data),
                    value.nbytes,
                    self.lib.AXCL_MEMCPY_HOST_TO_DEVICE,
                ),
                f"Upload({name})",
            )
            h2d_seconds += time.perf_counter() - started
            h2d_bytes += value.nbytes

        started = time.perf_counter()
        self._check(
            self.lib.axclrtEngineExecute(
                self.s._model_id[0], self.s._context_id[0], group, self.s._io[0]
            ),
            "Execute",
        )
        execute_seconds = time.perf_counter() - started

        values = {}
        d2h_seconds = 0.0
        d2h_bytes = 0
        for index, meta in enumerate(outputs):
            self._check(
                self.lib.axclrtEngineGetOutputBufferByIndex(
                    self.s._io[0], index, output_ptr, output_size
                ),
                f"GetOutputBuffer({meta.name})",
            )
            value = np.empty(meta.shape, dtype=meta.dtype)
            if value.nbytes > output_size[0]:
                raise ValueError(f"{meta.name}: {value.nbytes} > {output_size[0]}")
            started = time.perf_counter()
            self._check(
                self.lib.axclrtMemcpy(
                    self.ffi.cast("void *", value.ctypes.data),
                    output_ptr[0],
                    value.nbytes,
                    self.lib.AXCL_MEMCPY_DEVICE_TO_HOST,
                ),
                f"Download({meta.name})",
            )
            d2h_seconds += time.perf_counter() - started
            d2h_bytes += value.nbytes
            values[meta.name] = value
        return values, {
            "h2d_seconds": h2d_seconds,
            "execute_seconds": execute_seconds,
            "d2h_seconds": d2h_seconds,
            "h2d_bytes": h2d_bytes,
            "d2h_bytes": d2h_bytes,
            "total_seconds": h2d_seconds + execute_seconds + d2h_seconds,
        }


class TimedCPUTransformer(CPUTransformerINT4):
    def __init__(self, layer, max_positions=KV_LEN, threads=2):
        super().__init__(layer, max_positions=max_positions, threads=threads)
        self.times = defaultdict(float)
        self.matvec_calls = defaultdict(int)

    def _matvec_named(self, name, weights, x, out_features, in_features):
        started = time.perf_counter()
        result = super()._matvec(weights, x, out_features, in_features)
        self.times[f"matvec_{name}"] += time.perf_counter() - started
        self.matvec_calls[name] += 1
        return result

    def _norm_timed(self, name, x, weight):
        started = time.perf_counter()
        result = self._rms_norm(x, weight)
        self.times[name] += time.perf_counter() - started
        return result

    def step(self, hidden):
        started_total = time.perf_counter()
        if self.position >= self.max_positions:
            raise RuntimeError(f"layer {self.layer} KV capacity reached")
        residual = np.asarray(hidden, dtype=np.float32).reshape(HIDDEN)
        normed = self._norm_timed("rmsnorm_input", residual, self.input_norm)

        q = self._matvec_named(
            "q", self.weights["q_proj"], normed, HIDDEN, HIDDEN
        ) + self.q_bias
        k = self._matvec_named(
            "k", self.weights["k_proj"], normed, KV_DIM, HIDDEN
        ) + self.k_bias
        v = self._matvec_named(
            "v", self.weights["v_proj"], normed, KV_DIM, HIDDEN
        ) + self.v_bias

        rope_started = time.perf_counter()
        q = self._rope(q.reshape(Q_HEADS, HEAD_DIM), self.position)
        k = self._rope(k.reshape(KV_HEADS, HEAD_DIM), self.position)
        self.times["rope"] += time.perf_counter() - rope_started
        v = v.reshape(KV_HEADS, HEAD_DIM)
        self.k_cache[:, self.position, :] = k
        self.v_cache[:, self.position, :] = v

        keys = self.k_cache[:, : self.position + 1, :]
        values = self.v_cache[:, : self.position + 1, :]
        query_groups = q.reshape(KV_HEADS, Q_PER_KV, HEAD_DIM)
        attention_started = time.perf_counter()
        scores = np.einsum("hqd,hpd->hqp", query_groups, keys)
        scores *= np.float32(1.0 / np.sqrt(HEAD_DIM))
        self.times["attention_scores"] += time.perf_counter() - attention_started

        softmax_started = time.perf_counter()
        scores -= np.max(scores, axis=-1, keepdims=True)
        probabilities = np.exp(scores)
        probabilities /= np.sum(probabilities, axis=-1, keepdims=True)
        self.times["softmax"] += time.perf_counter() - softmax_started

        attention_value_started = time.perf_counter()
        attended = np.einsum("hqp,hpd->hqd", probabilities, values)
        self.times["attention_values"] += (
            time.perf_counter() - attention_value_started
        )
        attended = attended.reshape(HIDDEN)
        output = self._matvec_named(
            "o", self.weights["o_proj"], attended, HIDDEN, HIDDEN
        )
        residual = residual + output

        normed = self._norm_timed(
            "rmsnorm_post_attention", residual, self.post_norm
        )
        gate = self._matvec_named(
            "gate", self.weights["gate_proj"], normed, INTERMEDIATE, HIDDEN
        )
        up = self._matvec_named(
            "up", self.weights["up_proj"], normed, INTERMEDIATE, HIDDEN
        )
        silu_started = time.perf_counter()
        silu = gate / (1.0 + np.exp(-np.clip(gate, -80.0, 80.0)))
        mlp_input = silu * up
        self.times["silu_and_multiply"] += time.perf_counter() - silu_started
        mlp = self._matvec_named(
            "down", self.weights["down_proj"], mlp_input, HIDDEN, INTERMEDIATE
        )
        result = residual + mlp
        self.times["total"] += time.perf_counter() - started_total
        return result


def cache_output(outputs, prefix, length):
    values = [
        value for name, value in outputs.items()
        if name.lower().startswith(prefix) and value.shape == (1, length, KV_DIM)
    ]
    if len(values) != 1:
        raise RuntimeError(f"Cannot identify {prefix} cache: {list(outputs)}")
    return values[0]


class ProfiledHybrid:
    def __init__(self, threads=2):
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL / "tokenizer", local_files_only=True
        )
        self.embeddings = np.memmap(
            MODEL / "model.embed_tokens.weight.bfloat16.bin",
            mode="r", dtype=np.uint16, shape=(VOCAB, HIDDEN)
        )
        self.npu = {}
        self.cpu = [
            TimedCPUTransformer(layer, max_positions=KV_LEN, threads=threads)
            for layer in range(RESIDENT_LAYERS, LAYERS)
        ]
        self.head = CPUHeadINT4(threads=threads)
        self.k = np.zeros((RESIDENT_LAYERS, 1, KV_LEN, KV_DIM), dtype=BF16)
        self.v = np.zeros_like(self.k)
        self.position = 0

    def load(self):
        for layer in range(RESIDENT_LAYERS):
            session = axe.InferenceSession(
                str(MODEL / f"qwen2_p128_l{layer}_together.axmodel"),
                providers=PROVIDERS,
            )
            self.npu[layer] = TimedSession(session)

    def reset(self):
        self.k.fill(0)
        self.v.fill(0)
        for layer in self.cpu:
            layer.reset()
        self.position = 0

    def _npu(self, layer, hidden, position, group, mask, indices, profile):
        if group == 1:
            k_cache = np.zeros((1, 1, HIDDEN), dtype=BF16)
            v_cache = np.zeros((1, 1, HIDDEN), dtype=BF16)
        else:
            k_cache = self.k[layer]
            v_cache = self.v[layer]
        outputs, timing = self.npu[layer].run({
            "K_cache": k_cache,
            "V_cache": v_cache,
            "indices": indices,
            "input": np.ascontiguousarray(hidden),
            "mask": mask,
        }, group)
        profile.append(timing)
        length = PREFILL if group == 1 else 1
        self.k[layer, :, position:position + length, :] = cache_output(
            outputs, "k", length
        )[:, :length, :]
        self.v[layer, :, position:position + length, :] = cache_output(
            outputs, "v", length
        )[:, :length, :]
        return outputs["output"]

    def prefill(self, ids, profile):
        count = len(ids)
        hidden = np.zeros((1, PREFILL, HIDDEN), dtype=BF16)
        hidden[0, :count] = np.asarray(self.embeddings[ids], copy=True).view(BF16)
        indices = np.arange(PREFILL, dtype=np.uint32).reshape(1, PREFILL)
        mask = np.full((1, PREFILL, PREFILL), -65536, dtype=BF16)
        for row in range(PREFILL):
            mask[0, row, :row + 1] = 0
        for layer in range(RESIDENT_LAYERS):
            hidden = self._npu(layer, hidden, 0, 1, mask, indices, profile)
        hidden = np.asarray(hidden[0, :count], dtype=np.float32)
        for layer in self.cpu:
            hidden = layer.prefill(hidden)
        self.position = count
        return hidden[-1]

    def decode(self, token, profile):
        hidden = np.asarray(
            self.embeddings[[token]], copy=True
        ).view(BF16).reshape(1, 1, HIDDEN)
        indices = np.array([[self.position]], dtype=np.uint32)
        mask = np.full((1, 1, KV_LEN + 1), -65536, dtype=BF16)
        mask[:, :, :self.position] = 0
        mask[:, :, -1] = 0
        for layer in range(RESIDENT_LAYERS):
            hidden = self._npu(
                layer, hidden, self.position, 0, mask, indices, profile
            )
        hidden = np.asarray(hidden.reshape(HIDDEN), dtype=np.float32)
        for layer in self.cpu:
            hidden = layer.step(hidden)
        self.position += 1
        return hidden

    def close(self):
        for timed in self.npu.values():
            close_model(timed.session)
        self.npu.clear()


def summarize(values):
    if not values:
        return {}
    return {
        "count": len(values),
        "sum_seconds": float(np.sum(values)),
        "mean_seconds": float(np.mean(values)),
        "median_seconds": float(np.median(values)),
        "p95_seconds": float(np.percentile(values, 95)),
    }


def main():
    model = ProfiledHybrid()
    try:
        load_started = time.perf_counter()
        model.load()
        load_seconds = time.perf_counter() - load_started
        messages = [
            {"role": "system", "content": "You are a Python coding assistant."},
            {"role": "user", "content": PROMPT},
        ]
        text = model.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        ids = np.asarray(
            model.tokenizer.encode(text, add_special_tokens=False)
        )
        model.reset()
        prefill_profile = []
        prefill_started = time.perf_counter()
        hidden = model.prefill(ids, prefill_profile)
        logits_started = time.perf_counter()
        logits = model.head.run(hidden)
        head_prefill_seconds = time.perf_counter() - logits_started
        prefill_seconds = time.perf_counter() - prefill_started

        decode_records = []
        valid_ids = np.array(sorted({
            token_id for token_id in model.tokenizer.get_vocab().values()
            if 0 <= token_id < VOCAB
        }))
        token = int(valid_ids[np.argmax(logits[valid_ids])])
        for index in range(3):
            profile = []
            started = time.perf_counter()
            hidden = model.decode(token, profile)
            head_started = time.perf_counter()
            logits = model.head.run(hidden)
            head_seconds = time.perf_counter() - head_started
            sample_started = time.perf_counter()
            next_token = int(valid_ids[np.argmax(logits[valid_ids])])
            sample_seconds = time.perf_counter() - sample_started
            total_seconds = time.perf_counter() - started
            decode_records.append({
                "token_index": index,
                "token_in": token,
                "token_out": next_token,
                "total_seconds": total_seconds,
                "npu": profile,
                "cpu_layers": [
                    {
                        "layer": layer.layer,
                        "times": dict(layer.times),
                        "matvec_calls": dict(layer.matvec_calls),
                    }
                    for layer in model.cpu
                ],
                "head_seconds": head_seconds,
                "sampling_seconds": sample_seconds,
            })
            token = next_token

        npu_decode = [item for record in decode_records for item in record["npu"]]
        cpu_decode = [
            item for record in decode_records
            for item in record["cpu_layers"]
        ]
        result = {
            "timestamp": datetime.now().isoformat(),
            "prompt_tokens": len(ids),
            "load_seconds": load_seconds,
            "prefill_seconds": prefill_seconds,
            "prefill_npu": summarize([
                item["total_seconds"] for item in prefill_profile
            ]),
            "prefill_npu_bytes": {
                "h2d": sum(item["h2d_bytes"] for item in prefill_profile),
                "d2h": sum(item["d2h_bytes"] for item in prefill_profile),
            },
            "head_prefill_seconds": head_prefill_seconds,
            "decode": decode_records,
            "decode_summary": {
                "total_seconds": summarize([
                    item["total_seconds"] for item in decode_records
                ]),
                "npu_total_seconds": summarize([
                    item["total_seconds"] for item in npu_decode
                ]),
                "npu_h2d_seconds": summarize([
                    item["h2d_seconds"] for item in npu_decode
                ]),
                "npu_execute_seconds": summarize([
                    item["execute_seconds"] for item in npu_decode
                ]),
                "npu_d2h_seconds": summarize([
                    item["d2h_seconds"] for item in npu_decode
                ]),
                "npu_h2d_bytes": sum(item["h2d_bytes"] for item in npu_decode),
                "npu_d2h_bytes": sum(item["d2h_bytes"] for item in npu_decode),
                "head_seconds": summarize([
                    item["head_seconds"] for item in decode_records
                ]),
                "sampling_seconds": summarize([
                    item["sampling_seconds"] for item in decode_records
                ]),
            },
            "cpu_layer_decode": cpu_decode,
        }
        path = RESULTS / (
            f"qwen14b_profile_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        path.write_text(json.dumps(result, indent=2))
        print(json.dumps(result["decode_summary"], indent=2))
        print(f"Result: {path}")
    finally:
        model.close()
        _axclrt._finalize_axclrt()
        atexit.unregister(_axclrt._finalize_axclrt)
        _axclrt._all_model_instances.clear()
        gc.collect()


if __name__ == "__main__":
    main()
