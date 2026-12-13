import atexit
import gc
from pathlib import Path

import numpy as np
from axengine import _axclrt

from runtime.qwen14b_hybrid_cpu import (
    BF16,
    HIDDEN,
    KV_DIM,
    KV_LEN,
    LAYERS,
    MODEL,
    PREFILL,
    RESIDENT_LAYERS,
    HybridLLM,
    close_model,
    load_model,
)


class PersistentKVSession:
    """Keep decode K/V input tensors device-resident between AXCL calls."""

    def __init__(self, session):
        self.session = session
        self.s = session._sess
        self.lib = _axclrt.axclrt_lib
        self.ffi = _axclrt.axclrt_cffi
        self.input_indices = {
            meta.name: index
            for index, meta in enumerate(self.s.get_inputs(0))
        }
        self.output_indices = {
            meta.name: index
            for index, meta in enumerate(self.s.get_outputs(0))
        }

    def _check(self, ret, operation):
        if ret != 0:
            raise RuntimeError(f"{operation} failed: 0x{ret:08x}")

    def _context(self):
        self._check(
            self.lib.axclrtSetCurrentContext(self.s._thread_context[0]),
            "SetCurrentContext",
        )

    def _input_ptr(self, name):
        ptr = self.ffi.new("void **")
        size = self.ffi.new("uint64_t *")
        self._check(
            self.lib.axclrtEngineGetInputBufferByIndex(
                self.s._io[0], self.input_indices[name], ptr, size
            ),
            f"GetInputBuffer({name})",
        )
        return ptr[0], int(size[0])

    def _output_ptr(self, name):
        ptr = self.ffi.new("void **")
        size = self.ffi.new("uint64_t *")
        self._check(
            self.lib.axclrtEngineGetOutputBufferByIndex(
                self.s._io[0], self.output_indices[name], ptr, size
            ),
            f"GetOutputBuffer({name})",
        )
        return ptr[0], int(size[0])

    def _upload(self, name, value):
        value = np.ascontiguousarray(value)
        ptr, size = self._input_ptr(name)
        if value.nbytes > size:
            raise ValueError(f"{name}: {value.nbytes} > {size}")
        self._check(
            self.lib.axclrtMemcpy(
                ptr,
                self.ffi.cast("void *", value.ctypes.data),
                value.nbytes,
                self.lib.AXCL_MEMCPY_HOST_TO_DEVICE,
            ),
            f"Upload({name})",
        )

    def _download(self, name, group):
        meta = next(item for item in self.s.get_outputs(group) if item.name == name)
        ptr, size = self._output_ptr(name)
        value = np.empty(meta.shape, dtype=meta.dtype)
        if value.nbytes > size:
            raise ValueError(f"{name}: {value.nbytes} > {size}")
        self._check(
            self.lib.axclrtMemcpy(
                self.ffi.cast("void *", value.ctypes.data),
                ptr,
                value.nbytes,
                self.lib.AXCL_MEMCPY_DEVICE_TO_HOST,
            ),
            f"Download({name})",
        )
        return value

    def _execute(self, group):
        self._check(
            self.lib.axclrtEngineExecute(
                self.s._model_id[0], self.s._context_id[0], group, self.s._io[0]
            ),
            "Execute",
        )

    def _copy_output_slot_to_input(
        self, output_name, input_name, destination_position, source_position=0
    ):
        source, source_size = self._output_ptr(output_name)
        destination, destination_size = self._input_ptr(input_name)
        bytes_per_token = KV_DIM * np.dtype(BF16).itemsize
        source_offset = source_position * bytes_per_token
        destination_offset = destination_position * bytes_per_token
        if (
            source_offset + bytes_per_token > source_size
            or destination_offset + bytes_per_token > destination_size
        ):
            raise ValueError("K/V device buffer bounds check failed")
        source_slot = self.ffi.cast("char *", source) + source_offset
        destination_slot = self.ffi.cast("char *", destination) + destination_offset
        self._check(
            self.lib.axclrtMemcpy(
                destination_slot,
                source_slot,
                bytes_per_token,
                self.lib.AXCL_MEMCPY_DEVICE_TO_DEVICE,
            ),
            f"Device K/V slot update at {destination_position}",
        )

    def prefill(self, feed, count):
        self._context()
        for name, value in feed.items():
            self._upload(name, value)
        self._execute(1)

        # Clear the complete decode buffers once, then retain them on device.
        empty = np.zeros((1, KV_LEN, KV_DIM), dtype=BF16)
        self._upload("K_cache", empty)
        self._upload("V_cache", empty)
        for position in range(count):
            self._copy_output_slot_to_input(
                "K_cache_out", "K_cache", position, source_position=position
            )
            self._copy_output_slot_to_input(
                "V_cache_out", "V_cache", position, source_position=position
            )
        return self._download("output", 1)

    def decode(self, feed, position):
        self._context()
        for name, value in feed.items():
            if name not in ("K_cache", "V_cache"):
                self._upload(name, value)
        self._execute(0)
        self._copy_output_slot_to_input("K_cache_out", "K_cache", position)
        self._copy_output_slot_to_input("V_cache_out", "V_cache", position)
        return self._download("output", 0)


class PersistentHybrid(HybridLLM):
    def __init__(self, threads=2):
        super().__init__(threads=threads, allocate_host_kv=False)

    def load_npu(self, target=RESIDENT_LAYERS):
        for layer in range(target):
            self.npu[layer] = PersistentKVSession(load_model(
                MODEL / f"qwen2_p128_l{layer}_together.axmodel"
            ))

    def reset(self):
        for layer in self.cpu:
            layer.reset()
        self.position = 0

    def prefill(self, ids):
        count = len(ids)
        if not 0 < count <= PREFILL:
            raise ValueError("prompt must contain 1..128 tokens")
        hidden = np.zeros((1, PREFILL, HIDDEN), dtype=BF16)
        hidden[0, :count] = self.embed(ids)
        indices = np.arange(PREFILL, dtype=np.uint32).reshape(1, PREFILL)
        mask = np.full((1, PREFILL, PREFILL), -65536, dtype=BF16)
        for row in range(PREFILL):
            mask[0, row, :row + 1] = 0
        for layer in range(RESIDENT_LAYERS):
            hidden = self.npu[layer].prefill({
                "K_cache": np.zeros((1, 1, HIDDEN), dtype=BF16),
                "V_cache": np.zeros((1, 1, HIDDEN), dtype=BF16),
                "indices": indices,
                "input": np.ascontiguousarray(hidden),
                "mask": mask,
            }, count)
        hidden = np.asarray(hidden[0, :count], dtype=np.float32)
        for layer in self.cpu:
            hidden = layer.prefill(hidden)
        self.position = count
        return self.head.run(hidden[-1])

    def decode(self, token):
        if self.position >= KV_LEN:
            raise RuntimeError("context capacity reached")
        hidden = self.embed([token]).reshape(1, 1, HIDDEN)
        indices = np.array([[self.position]], dtype=np.uint32)
        mask = np.full((1, 1, KV_LEN + 1), -65536, dtype=BF16)
        mask[:, :, :self.position] = 0
        mask[:, :, -1] = 0
        for layer in range(RESIDENT_LAYERS):
            hidden = self.npu[layer].decode({
                "K_cache": None,
                "V_cache": None,
                "indices": indices,
                "input": np.ascontiguousarray(hidden),
                "mask": mask,
            }, self.position)
        hidden = np.asarray(hidden.reshape(HIDDEN), dtype=np.float32)
        for layer in self.cpu:
            hidden = layer.step(hidden)
        self.position += 1
        return self.head.run(hidden)

    def close(self):
        for persistent in self.npu.values():
            close_model(persistent.session)
        self.npu.clear()


def main():
    model = PersistentHybrid()
    try:
        model.load_npu()
        prompt = (
            "Write a Python function add_numbers(a, b) "
            "that returns their sum. Output only code."
        )
        first = model.generate(prompt, 24, "persistent_kv_experiment_1")
        second = model.generate(prompt, 24, "persistent_kv_experiment_2")
        print("Reset reproducibility:", first == second)
    finally:
        model.close()
        _axclrt._finalize_axclrt()
        atexit.unregister(_axclrt._finalize_axclrt)
        _axclrt._all_model_instances.clear()
        gc.collect()


if __name__ == "__main__":
    main()
