import argparse
import atexit
import gc
import json
import time
from pathlib import Path

import numpy as np
import ml_dtypes
import axengine as axe
from axengine import _axclrt

from runtime.qwen14b_hybrid_cpu import MODEL, PROVIDERS, cmm_used, system_metrics

BF16 = ml_dtypes.bfloat16
HIDDEN = 5120
KV_DIM = 1024
KV_LEN = 1023


def check(lib, ffi, ret, operation):
    if ret != 0:
        raise RuntimeError(f"{operation} failed: 0x{ret:08x}")


class RawSession:
    def __init__(self, session):
        self.session = session
        self.s = session._sess
        self.lib = _axclrt.axclrt_lib
        self.ffi = _axclrt.axclrt_cffi
        self.inputs = {
            meta.name: index
            for index, meta in enumerate(self.s.get_inputs(0))
        }
        self.outputs = {
            meta.name: index
            for index, meta in enumerate(self.s.get_outputs(0))
        }

    def context(self):
        check(
            self.lib, self.ffi,
            self.lib.axclrtSetCurrentContext(self.s._thread_context[0]),
            "SetCurrentContext",
        )

    def ptr(self, name, output=False):
        ptr = self.ffi.new("void **")
        size = self.ffi.new("uint64_t *")
        index = (self.outputs if output else self.inputs)[name]
        fn = (
            self.lib.axclrtEngineGetOutputBufferByIndex
            if output else self.lib.axclrtEngineGetInputBufferByIndex
        )
        check(
            self.lib, self.ffi,
            fn(self.s._io[0], index, ptr, size),
            f"GetBuffer({name})",
        )
        return ptr[0], int(size[0])

    def set_buffer(self, name, ptr, size, output=False):
        index = (self.outputs if output else self.inputs)[name]
        fn = (
            self.lib.axclrtEngineSetOutputBufferByIndex
            if output else self.lib.axclrtEngineSetInputBufferByIndex
        )
        check(
            self.lib, self.ffi,
            fn(self.s._io[0], index, ptr, size),
            f"SetBuffer({name})",
        )

    def upload(self, name, value):
        value = np.ascontiguousarray(value)
        ptr, size = self.ptr(name)
        if value.nbytes > size:
            raise ValueError(f"{name}: {value.nbytes} > {size}")
        check(
            self.lib, self.ffi,
            self.lib.axclrtMemcpy(
                ptr, self.ffi.cast("void *", value.ctypes.data),
                value.nbytes, self.lib.AXCL_MEMCPY_HOST_TO_DEVICE,
            ),
            f"Upload({name})",
        )

    def download(self, name, shape, dtype):
        ptr, size = self.ptr(name, output=True)
        value = np.empty(shape, dtype=dtype)
        if value.nbytes > size:
            raise ValueError(f"{name}: {value.nbytes} > {size}")
        check(
            self.lib, self.ffi,
            self.lib.axclrtMemcpy(
                self.ffi.cast("void *", value.ctypes.data),
                ptr, value.nbytes, self.lib.AXCL_MEMCPY_DEVICE_TO_HOST,
            ),
            f"Download({name})",
        )
        return value

    def execute(self):
        check(
            self.lib, self.ffi,
            self.lib.axclrtEngineExecute(
                self.s._model_id[0], self.s._context_id[0], 0, self.s._io[0]
            ),
            "Execute",
        )


def decode_feed(token_position=0):
    return {
        "K_cache": np.zeros((1, KV_LEN, KV_DIM), dtype=BF16),
        "V_cache": np.zeros((1, KV_LEN, KV_DIM), dtype=BF16),
        "indices": np.array([[token_position]], dtype=np.uint32),
        "input": np.linspace(
            -1.0, 1.0, HIDDEN, dtype=np.float32
        ).reshape(1, 1, HIDDEN).astype(BF16),
        "mask": np.full(
            (1, 1, KV_LEN + 1), -65536, dtype=BF16
        ),
    }


def run_shared(raw0, raw1, feed0, feed1, position):
    raw0.context()
    original_input1 = raw1.ptr("input")
    original_k0 = raw0.ptr("K_cache", output=False)
    original_v0 = raw0.ptr("V_cache", output=False)
    original_k1 = raw1.ptr("K_cache", output=False)
    original_v1 = raw1.ptr("V_cache", output=False)
    original_out0 = {
        name: raw0.ptr(name, output=True)
        for name in ("output", "K_cache_out", "V_cache_out")
    }
    original_out1 = {
        name: raw1.ptr(name, output=True)
        for name in ("K_cache_out", "V_cache_out")
    }
    bytes_per_token = KV_DIM * np.dtype(BF16).itemsize
    try:
        for raw, k_ptr, v_ptr in (
            (raw0, original_k0[0], original_v0[0]),
            (raw1, original_k1[0], original_v1[0]),
        ):
            raw.set_buffer(
                "K_cache_out",
                raw.ffi.cast("char *", k_ptr) + position * bytes_per_token,
                bytes_per_token,
                output=True,
            )
            raw.set_buffer(
                "V_cache_out",
                raw.ffi.cast("char *", v_ptr) + position * bytes_per_token,
                bytes_per_token,
                output=True,
            )
        for name, value in feed0.items():
            raw0.upload(name, value)
        raw0.execute()
        out0_ptr, out0_size = raw0.ptr("output", output=True)
        raw1.set_buffer("input", out0_ptr, out0_size)
        for name, value in feed1.items():
            if name != "input":
                raw1.upload(name, value)

        raw1.execute()
        raw1.context()
        hidden = np.empty((1, 1, HIDDEN), dtype=BF16)
        out1_ptr, out1_size = raw1.ptr("output", output=True)
        check(
            raw1.lib, raw1.ffi,
            raw1.lib.axclrtMemcpy(
                raw1.ffi.cast("void *", hidden.ctypes.data),
                out1_ptr, hidden.nbytes,
                raw1.lib.AXCL_MEMCPY_DEVICE_TO_HOST,
            ),
            "Download(shared hidden)",
        )
        def read_slot(raw, ptr, dtype):
            value = np.empty((1, 1, KV_DIM), dtype=dtype)
            source = raw.ffi.cast("char *", ptr) + position * bytes_per_token
            check(
                raw.lib, raw.ffi,
                raw.lib.axclrtMemcpy(
                    raw.ffi.cast("void *", value.ctypes.data),
                    source, value.nbytes,
                    raw.lib.AXCL_MEMCPY_DEVICE_TO_HOST,
                ),
                "Download(shared cache slot)",
            )
            return value

        return (
            hidden,
            read_slot(raw0, original_k0[0], BF16),
            read_slot(raw0, original_v0[0], BF16),
            read_slot(raw1, original_k1[0], BF16),
            read_slot(raw1, original_v1[0], BF16),
        )
    finally:
        raw1.set_buffer("input", *original_input1)
        for raw, saved in ((raw0, original_out0), (raw1, original_out1)):
            for name, ptr_size in saved.items():
                raw.set_buffer(name, *ptr_size, output=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()

    sessions = [
        axe.InferenceSession(
            str(MODEL / f"qwen2_p128_l{i}_together.axmodel"),
            providers=PROVIDERS,
        )
        for i in (0, 1)
    ]
    raws = [RawSession(session) for session in sessions]
    feed0 = decode_feed()
    feed1 = decode_feed()
    baseline_outputs = []
    baseline_ms = []
    shared_ms = []
    shared_outputs = []
    before = system_metrics()
    try:
        for _ in range(args.iterations):
            started = time.perf_counter()
            values0 = sessions[0].run(None, feed0, shape_group=0)
            values1 = sessions[1].run(
                None,
                {
                    **feed1,
                    "input": {
                        meta.name: value
                        for meta, value in zip(
                            sessions[0].get_outputs(0), values0
                        )
                    }["output"],
                },
                shape_group=0,
            )
            baseline_ms.append((time.perf_counter() - started) * 1000.0)
            baseline_outputs.append({
                "hidden0": np.array(values0[0], copy=True),
                "hidden1": np.array(values1[0], copy=True),
                "k0": np.array(values0[1], copy=True),
                "v0": np.array(values0[2], copy=True),
                "k1": np.array(values1[1], copy=True),
                "v1": np.array(values1[2], copy=True),
            })

            started = time.perf_counter()
            shared_outputs.append(
                run_shared(raws[0], raws[1], feed0, feed1, 0)
            )
            shared_ms.append((time.perf_counter() - started) * 1000.0)
        after = system_metrics()
        result = {
            "experiment": "two_layer_npu_buffer_sharing",
            "iterations": args.iterations,
            "baseline_ms": baseline_ms,
            "shared_ms": shared_ms,
            "baseline_mean_ms": float(np.mean(baseline_ms)),
            "shared_mean_ms": float(np.mean(shared_ms)),
            "cmm_mib": cmm_used(),
            "resource_before": before,
            "resource_after": after,
            "hidden_max_abs": float(max(
                np.max(np.abs(base["hidden1"] - shared[0]))
                for base, shared in zip(baseline_outputs, shared_outputs)
            )),
            "hidden_relative_l2": float(max(
                np.linalg.norm(base["hidden1"] - shared[0])
                / np.linalg.norm(base["hidden1"])
                for base, shared in zip(baseline_outputs, shared_outputs)
            )),
            "kv_max_abs": float(max(
                max(
                    np.max(np.abs(base[key] - shared[index]))
                    for key, index in (("k0", 1), ("v0", 2), ("k1", 3), ("v1", 4))
                )
                for base, shared in zip(baseline_outputs, shared_outputs)
            )),
            "repeat_digest": [
                float(np.sum(value.astype(np.float32)))
                for value in shared_outputs
            ],
        }
    finally:
        for session in sessions:
            inner = session._sess
            inner._unload()
            if inner in _axclrt._all_model_instances:
                _axclrt._all_model_instances.remove(inner)
        _axclrt._finalize_axclrt()
        atexit.unregister(_axclrt._finalize_axclrt)
        _axclrt._all_model_instances.clear()
        gc.collect()
    args.result.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
