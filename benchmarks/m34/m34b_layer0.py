import atexit
import gc
import importlib.util
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks/m34"
MODEL = ROOT / "models/m31_qwen7b_m4_ctx2048"
RUNTIME = ROOT / "runtime/qwen7b_m31_persistent_kv.py"
LAYER = 0
GROUP = 4
CAPACITY = 512
WIDTH = 4
HIDDEN = 3584
KV_DIM = 512
KV_LEN = 2047
BF16_BYTES = 2
PROMPT = (
    "Write a Python function add_numbers(a, b) that returns their sum. "
    "Output only code."
)
CANDIDATES = [73594, 12669, 198, 750]


def load_runtime():
    spec = importlib.util.spec_from_file_location("m31_runtime_m34b", RUNTIME)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {RUNTIME}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def finite(array):
    return bool(np.isfinite(np.asarray(array).astype(np.float32)).all())


def metrics():
    text = subprocess.run(
        ["/usr/bin/axcl/axcl-smi"], capture_output=True, text=True, check=True
    ).stdout
    match = re.search(r"(\d+)\s*MiB\s*/\s*7040\s*MiB", text)
    if not match:
        raise RuntimeError("Unable to parse AXCL CMM usage")
    return {"cmm_mib": int(match.group(1)), "axcl_smi": text}


class ExactGroupIO:
    def __init__(self, session, group):
        self.session = session
        self.s = session._sess
        self.group = group
        self.lib = self.s.lib if hasattr(self.s, "lib") else None
        from axengine import _axclrt

        self.axcl = _axclrt
        self.ffi = _axclrt.axclrt_cffi
        self.info = self.s._info[0]
        self.io = self.ffi.new("axclrtEngineIO *")
        self.check(
            self.axcl.axclrt_lib.axclrtEngineCreateIO(self.info, self.io),
            "Create group IO",
        )
        self.buffers = []
        self.input_names = [x.name for x in self.s.get_inputs(group)]
        self.output_names = [x.name for x in self.s.get_outputs(group)]
        self.input_meta = self.s.get_inputs(group)
        self.output_meta = self.s.get_outputs(group)
        for index in range(len(self.input_names)):
            self._allocate(index, True)
        for index in range(len(self.output_names)):
            self._allocate(index, False)

    def check(self, result, operation):
        if result != 0:
            raise RuntimeError(f"{operation} failed: 0x{result:08x}")

    def _allocate(self, index, input_buffer):
        size = (
            self.axcl.axclrt_lib.axclrtEngineGetInputSizeByIndex(
                self.info, self.group, index
            )
            if input_buffer
            else self.axcl.axclrt_lib.axclrtEngineGetOutputSizeByIndex(
                self.info, self.group, index
            )
        )
        ptr = self.ffi.new("void **")
        self.check(
            self.axcl.axclrt_lib.axclrtMalloc(
                ptr, size, self.axcl.axclrt_lib.AXCL_MEM_MALLOC_NORMAL_ONLY
            ),
            "Allocate group buffer",
        )
        self.buffers.append(ptr[0])
        if input_buffer:
            self.check(
                self.axcl.axclrt_lib.axclrtEngineSetInputBufferByIndex(
                    self.io[0], index, ptr[0], size
                ),
                "Bind group input",
            )
        else:
            self.check(
                self.axcl.axclrt_lib.axclrtEngineSetOutputBufferByIndex(
                    self.io[0], index, ptr[0], size
                ),
                "Bind group output",
            )

    def upload(self, name, value):
        index = self.input_names.index(name)
        value = np.ascontiguousarray(value)
        expected = self.input_meta[index]
        if tuple(value.shape) != tuple(expected.shape) or value.dtype != expected.dtype:
            raise ValueError(
                f"{name}: expected {expected.shape}/{expected.dtype}, "
                f"got {value.shape}/{value.dtype}"
            )
        ptr = self.ffi.new("void **")
        size = self.ffi.new("uint64_t *")
        self.check(
            self.axcl.axclrt_lib.axclrtEngineGetInputBufferByIndex(
                self.io[0], index, ptr, size
            ),
            "Get group input",
        )
        self.check(
            self.axcl.axclrt_lib.axclrtMemcpy(
                ptr[0],
                self.ffi.cast("void *", value.ctypes.data),
                value.nbytes,
                self.axcl.axclrt_lib.AXCL_MEMCPY_HOST_TO_DEVICE,
            ),
            "Upload group input",
        )

    def execute(self):
        self.check(
            self.axcl.axclrt_lib.axclrtSetCurrentContext(
                self.s._thread_context[0]
            ),
            "Set context",
        )
        self.check(
            self.axcl.axclrt_lib.axclrtEngineExecute(
                self.s._model_id[0],
                self.s._context_id[0],
                self.group,
                self.io[0],
            ),
            "Execute group",
        )

    def download(self, name):
        index = self.output_names.index(name)
        meta = self.output_meta[index]
        value = np.empty(meta.shape, dtype=meta.dtype)
        ptr = self.ffi.new("void **")
        size = self.ffi.new("uint64_t *")
        self.check(
            self.axcl.axclrt_lib.axclrtEngineGetOutputBufferByIndex(
                self.io[0], index, ptr, size
            ),
            "Get group output",
        )
        self.check(
            self.axcl.axclrt_lib.axclrtMemcpy(
                self.ffi.cast("void *", value.ctypes.data),
                ptr[0],
                value.nbytes,
                self.axcl.axclrt_lib.AXCL_MEMCPY_DEVICE_TO_HOST,
            ),
            "Download group output",
        )
        return value

    def close(self):
        for ptr in self.buffers:
            self.axcl.axclrt_lib.axclrtFree(ptr)
        self.buffers.clear()
        if self.io is not None:
            self.axcl.axclrt_lib.axclrtEngineDestroyIO(self.io[0])
            self.io = None


def device_buffer(runtime_session, name, output=False):
    ptr = runtime_session.output_ptr(name) if output else runtime_session.input_ptr(name)
    return ptr[0], ptr[1]


def copy_device_to_host(runtime_session, name, shape, dtype, output=False):
    from axengine import _axclrt

    value = np.empty(shape, dtype=dtype)
    ptr, size = device_buffer(runtime_session, name, output=output)
    if value.nbytes > size:
        raise ValueError(f"{name}: host copy exceeds device buffer")
    runtime_session.check(
        runtime_session.lib.axclrtMemcpy(
            runtime_session.ffi.cast("void *", value.ctypes.data),
            ptr,
            value.nbytes,
            runtime_session.lib.AXCL_MEMCPY_DEVICE_TO_HOST,
        ),
        f"Download authoritative {name}",
    )
    return value


def initialise_device_cache(layer_session):
    zeros = np.zeros((1, KV_LEN, KV_DIM), dtype=np.dtype("bfloat16"))
    layer_session.upload("K_cache", zeros)
    layer_session.upload("V_cache", zeros)


def decode_layer(layer_session, embedding, position):
    indices = np.array([[position]], dtype=np.uint32)
    mask = np.full((1, 1, KV_LEN + 1), -65536, dtype=np.dtype("bfloat16"))
    mask[:, :, :position] = 0
    mask[:, :, -1] = 0
    hidden = layer_session.decode(
        {
            "indices": indices,
            "input": np.ascontiguousarray(embedding),
            "mask": mask,
        },
        position,
    )
    key = copy_device_to_host(
        layer_session,
        "K_cache",
        (1, KV_LEN, KV_DIM),
        np.dtype("bfloat16"),
    )[0, position].copy()
    value = copy_device_to_host(
        layer_session,
        "V_cache",
        (1, KV_LEN, KV_DIM),
        np.dtype("bfloat16"),
    )[0, position].copy()
    return hidden, key, value


def replay(layer_session, embeddings, tokens):
    initialise_device_cache(layer_session)
    hidden = None
    for position, token in enumerate(tokens):
        hidden, _, _ = decode_layer(
            layer_session, embeddings([int(token)]).reshape(1, 1, HIDDEN), position
        )
    key = copy_device_to_host(
        layer_session, "K_cache", (1, KV_LEN, KV_DIM), np.dtype("bfloat16")
    )
    value = copy_device_to_host(
        layer_session, "V_cache", (1, KV_LEN, KV_DIM), np.dtype("bfloat16")
    )
    return {"hidden": hidden, "k": key, "v": value}


def run_group4(group, embeddings, prefix, candidates, committed):
    k_cache = np.zeros((1, CAPACITY, KV_DIM), dtype=np.dtype("bfloat16"))
    v_cache = np.zeros_like(k_cache)
    k_cache[0, :prefix] = committed["k"][0, :prefix]
    v_cache[0, :prefix] = committed["v"][0, :prefix]
    positions = np.arange(prefix, prefix + WIDTH, dtype=np.uint32).reshape(1, WIDTH)
    mask = np.full((1, WIDTH, CAPACITY + WIDTH), -65536, dtype=np.dtype("bfloat16"))
    for row in range(WIDTH):
        mask[0, row, :prefix] = 0
        mask[0, row, CAPACITY:CAPACITY + row + 1] = 0
    group.upload("K_cache", k_cache)
    group.upload("V_cache", v_cache)
    group.upload("indices", positions)
    group.upload("input", embeddings(candidates).reshape(1, WIDTH, HIDDEN))
    group.upload("mask", mask)
    group.execute()
    return {
        "hidden": group.download("output"),
        "k": group.download("K_cache_out"),
        "v": group.download("V_cache_out"),
    }


def main():
    runtime = load_runtime()
    tokenizer = runtime.AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    text = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "You are a Python coding assistant."},
            {"role": "user", "content": PROMPT},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_tokens = [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
    if len(prompt_tokens) != 39:
        raise RuntimeError(f"Unexpected prompt length: {len(prompt_tokens)}")

    before = metrics()
    session = runtime.load_model(MODEL / "qwen2_p4_l0_together.axmodel")
    layer = runtime.PersistentKVSession(session)
    group = None
    try:
        group = ExactGroupIO(session, GROUP)
        # Use the runtime's actual embedding file without loading more AXModels.
        embedding_table = np.memmap(
            MODEL / "model.embed_tokens.weight.bfloat16.bin",
            mode="r",
            dtype=np.uint16,
            shape=(runtime.VOCAB, HIDDEN),
        )
        embeddings = lambda ids: np.array(embedding_table[ids], copy=True).view(
            runtime.BF16
        )

        sequential_prefix = replay(layer, embeddings, prompt_tokens)
        sequential = []
        for token in CANDIDATES:
            hidden, key, value = decode_layer(
                layer,
                embeddings([token]).reshape(1, 1, HIDDEN),
                len(prompt_tokens) + len(sequential),
            )
            sequential.append({"hidden": hidden.copy(), "k": key, "v": value})

        verification_prefix = replay(layer, embeddings, prompt_tokens)
        committed_before = {
            "k": copy_device_to_host(
                layer, "K_cache", (1, KV_LEN, KV_DIM), runtime.BF16
            ),
            "v": copy_device_to_host(
                layer, "V_cache", (1, KV_LEN, KV_DIM), runtime.BF16
            ),
        }
        verified = run_group4(
            group,
            embeddings,
            len(prompt_tokens),
            CANDIDATES,
            committed_before,
        )
        committed_after = {
            "k": copy_device_to_host(
                layer, "K_cache", (1, KV_LEN, KV_DIM), runtime.BF16
            ),
            "v": copy_device_to_host(
                layer, "V_cache", (1, KV_LEN, KV_DIM), runtime.BF16
            ),
        }

        rows = []
        for index in range(WIDTH):
            seq = sequential[index]
            ver_hidden = verified["hidden"][:, index:index + 1]
            ver_k = verified["k"][0, index]
            ver_v = verified["v"][0, index]
            rows.append({
                "position": index,
                "token_id": CANDIDATES[index],
                "hidden_exact": bool(np.array_equal(seq["hidden"], ver_hidden)),
                "k_exact": bool(np.array_equal(seq["k"], ver_k)),
                "v_exact": bool(np.array_equal(seq["v"], ver_v)),
                "sequential_hidden_finite": finite(seq["hidden"]),
                "verification_hidden_finite": finite(ver_hidden),
                "sequential_k_finite": finite(seq["k"]),
                "verification_k_finite": finite(ver_k),
                "sequential_v_finite": finite(seq["v"]),
                "verification_v_finite": finite(ver_v),
                "hidden_max_abs": float(np.max(np.abs(
                    seq["hidden"].astype(np.float32) - ver_hidden.astype(np.float32)
                ))),
                "k_max_abs": float(np.max(np.abs(
                    seq["k"].astype(np.float32) - ver_k.astype(np.float32)
                ))),
                "v_max_abs": float(np.max(np.abs(
                    seq["v"].astype(np.float32) - ver_v.astype(np.float32)
                ))),
            })
        payload = {
            "benchmark": "M34B layer-0 device-cache correctness",
            "layer": LAYER,
            "shape_group": GROUP,
            "capacity": CAPACITY,
            "width": WIDTH,
            "prompt_token_ids": prompt_tokens,
            "candidate_token_ids": CANDIDATES,
            "rows": rows,
            "committed_device_cache_immutable": bool(
                np.array_equal(
                    committed_before["k"][:, :len(prompt_tokens)],
                    committed_after["k"][:, :len(prompt_tokens)],
                )
                and np.array_equal(
                    committed_before["v"][:, :len(prompt_tokens)],
                    committed_after["v"][:, :len(prompt_tokens)],
                )
            ),
            "verification_outputs_finite": all(
                row["verification_hidden_finite"]
                and row["verification_k_finite"]
                and row["verification_v_finite"]
                for row in rows
            ),
            "correctness_pass": all(
                row["hidden_exact"] and row["k_exact"] and row["v_exact"]
                for row in rows
            ),
            "metrics_before": before,
        }
        (OUT / "m34b_layer0_results.json").write_text(
            json.dumps(payload, indent=2) + "\n"
        )
        print(json.dumps(payload, indent=2))
    finally:
        if group is not None:
            group.close()
        runtime.close_model(session)
        cleanup = metrics()
        (OUT / "m34b_layer0_cleanup.json").write_text(
            json.dumps(cleanup, indent=2) + "\n"
        )
        runtime._axclrt._finalize_axclrt()
        atexit.unregister(runtime._axclrt._finalize_axclrt)
        runtime._axclrt._all_model_instances.clear()
        gc.collect()


if __name__ == "__main__":
    main()
