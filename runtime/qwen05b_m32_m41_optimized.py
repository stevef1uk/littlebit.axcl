import importlib.util
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = ROOT / "runtime/qwen05b_m32_persistent_kv.py"
SPEC = importlib.util.spec_from_file_location("m41_m32_base", BASE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Unable to load {BASE_PATH}")
_base = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(_base)

LAYERS = _base.LAYERS
HIDDEN = _base.HIDDEN
KV_DIM = _base.KV_DIM
KV_LEN = _base.KV_LEN
PREFILL = _base.PREFILL
VOCAB = _base.VOCAB
BF16 = _base.BF16
PROVIDERS = _base.PROVIDERS
MODEL = _base.MODEL
AutoTokenizer = _base.AutoTokenizer
_axclrt = _base._axclrt
system_metrics = _base.system_metrics
load_model = _base.load_model
close_model = _base.close_model


def _buffer(session, name, output=False):
    return (
        session.output_ptr(name)
        if output
        else session.input_ptr(name)
    )


def _bind_input(session, name, pointer, size):
    index = session.input_indices[name]
    meta = next(item for item in session.s.get_inputs(0) if item.name == name)
    expected = int(np.prod(meta.shape)) * meta.dtype.itemsize
    if size < expected:
        raise RuntimeError(
            f"{name} buffer too small: {size} < {expected}"
        )
    session.check(
        session.lib.axclrtEngineSetInputBufferByIndex(
            session.s._io[0], index, pointer, size
        ),
        f"Bind shared {name} buffer",
    )


class Qwen7B(_base.Qwen7B):
    def __init__(self, chain_hidden=True, shared_io=True):
        super().__init__()
        self.chain_hidden = chain_hidden
        self.shared_io = shared_io
        self.last_profile = {}
        self._shared_sources = {}

    def load(self):
        loading = super().load()
        if self.chain_hidden:
            for previous, current in zip(
                self.npu.values(), list(self.npu.values())[1:]
            ):
                pointer, size = _buffer(previous, "output", output=True)
                _bind_input(current, "input", pointer, size)
        if self.shared_io:
            source = self.npu[0]
            for name in ("indices", "mask"):
                pointer, size = _buffer(source, name)
                self._shared_sources[name] = (pointer, size)
                for layer in range(1, LAYERS):
                    _bind_input(self.npu[layer], name, pointer, size)
        return loading

    def _upload_decode_inputs(self, hidden, indices, mask):
        h2d_hidden = 0.0
        io_uploads = 0.0
        if self.shared_io:
            started = time.perf_counter()
            self.npu[0].upload("indices", indices)
            self.npu[0].upload("mask", mask)
            io_uploads += (time.perf_counter() - started) * 1000.0
        for layer in range(LAYERS):
            if not self.shared_io:
                started = time.perf_counter()
                self.npu[layer].upload("indices", indices)
                self.npu[layer].upload("mask", mask)
                io_uploads += (time.perf_counter() - started) * 1000.0
            if layer == 0:
                started = time.perf_counter()
                self.npu[layer].upload("input", hidden)
                h2d_hidden += (time.perf_counter() - started) * 1000.0
        return h2d_hidden, io_uploads

    def decode(self, token):
        if self.position >= KV_LEN:
            raise RuntimeError("context capacity reached")
        started_total = time.perf_counter()
        started_host = time.perf_counter()
        hidden = self.embed([token]).reshape(1, 1, HIDDEN)
        indices = np.array([[self.position]], dtype=np.uint32)
        mask = np.full((1, 1, KV_LEN + 1), -65536, dtype=BF16)
        mask[:, :, :self.position] = 0
        mask[:, :, -1] = 0
        host_prepare_ms = (time.perf_counter() - started_host) * 1000.0
        h2d_hidden, io_uploads = self._upload_decode_inputs(
            np.ascontiguousarray(hidden), indices, mask
        )
        npu_ms = 0.0
        kv_copy_ms = 0.0
        d2h_hidden = 0.0
        for layer in range(LAYERS):
            started = time.perf_counter()
            self.npu[layer].execute(0)
            npu_ms += (time.perf_counter() - started) * 1000.0
            started = time.perf_counter()
            self.npu[layer].copy_cache_slot(
                "K_cache_out", "K_cache", self.position
            )
            self.npu[layer].copy_cache_slot(
                "V_cache_out", "V_cache", self.position
            )
            kv_copy_ms += (time.perf_counter() - started) * 1000.0
            if layer == LAYERS - 1 or not self.chain_hidden:
                started = time.perf_counter()
                hidden = self.npu[layer].download("output", 0)
                d2h_hidden += (time.perf_counter() - started) * 1000.0
                if not self.chain_hidden and layer < LAYERS - 1:
                    started = time.perf_counter()
                    self.npu[layer + 1].upload(
                        "input", np.ascontiguousarray(hidden)
                    )
                    h2d_hidden += (
                        time.perf_counter() - started
                    ) * 1000.0
        started = time.perf_counter()
        logits = self.head_run(np.asarray(
            hidden.reshape(HIDDEN), dtype=BF16
        ))
        head_ms = (time.perf_counter() - started) * 1000.0
        self.position += 1
        total_ms = (time.perf_counter() - started_total) * 1000.0
        component_ms = (
            host_prepare_ms + h2d_hidden + io_uploads + npu_ms
            + kv_copy_ms + d2h_hidden + head_ms
        )
        self.last_profile = {
            "total_ms": total_ms,
            "host_overhead_ms": max(0.0, total_ms - component_ms),
            "hidden_h2d_ms": h2d_hidden,
            "mask_index_upload_ms": io_uploads,
            "kv_slot_copy_ms": kv_copy_ms,
            "npu_execution_ms": npu_ms,
            "hidden_d2h_ms": d2h_hidden,
            "vocabulary_head_ms": head_ms,
            "host_prepare_ms": host_prepare_ms,
        }
        return logits
