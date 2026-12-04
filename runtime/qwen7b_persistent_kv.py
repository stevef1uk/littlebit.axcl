import argparse
import atexit
import gc
import json
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

import axengine as axe
import ml_dtypes
import numpy as np
from axengine import _axclrt
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/qwen_coder_7b_s4_ctx2048"
RESULTS = ROOT / "benchmarks"
LAYERS = 28
HIDDEN = 3584
KV_DIM = 512
KV_LEN = 2047
PREFILL = 128
VOCAB = 152064
BF16 = ml_dtypes.bfloat16
PROVIDERS = ["AXCLRTExecutionProvider"]
PROMPT = (
    "Write a Python function add_numbers(a, b) "
    "that returns their sum. Output only code."
)

_axclrt.AXCLRTSession.__del__ = lambda self: None


def cmm_used():
    for _ in range(3):
        result = subprocess.run(
            ["/usr/bin/axcl/axcl-smi"],
            capture_output=True,
            text=True,
            check=True,
        )
        match = re.search(r"(\d+)\s*MiB\s*/\s*7040\s*MiB", result.stdout)
        if match:
            return int(match.group(1))
        time.sleep(0.2)
    raise RuntimeError("Unable to parse AXCL CMM usage")


def system_metrics():
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, value = line.split(":", 1)
        memory[name] = int(value.strip().split()[0]) * 1024
    smi = subprocess.run(
        ["/usr/bin/axcl/axcl-smi"], capture_output=True, text=True, check=True
    )
    temp = re.search(r"\|\s*--\s+(\d+)C", smi.stdout)
    temperatures = {}
    for path in sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp")):
        try:
            temperatures[path.parent.name] = int(path.read_text()) / 1000.0
        except (OSError, ValueError):
            pass
    return {
        "cmm_mib": cmm_used(),
        "ram_used_mib": (
            memory["MemTotal"] - memory["MemAvailable"]
        ) / 2**20,
        "ram_available_mib": memory["MemAvailable"] / 2**20,
        "swap_used_mib": (
            memory["SwapTotal"] - memory["SwapFree"]
        ) / 2**20,
        "cpu_temperatures_c": temperatures,
        "npu_temperature_c": float(temp.group(1)) if temp else None,
        "throttling": subprocess.run(
            ["vcgencmd", "get_throttled"], capture_output=True,
            text=True, check=False
        ).stdout.strip(),
    }


def load_model(path):
    return axe.InferenceSession(str(path), providers=PROVIDERS)


def close_model(session):
    inner = session._sess
    inner._unload()
    if inner in _axclrt._all_model_instances:
        _axclrt._all_model_instances.remove(inner)


class PersistentKVSession:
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

    def check(self, ret, operation):
        if ret != 0:
            raise RuntimeError(f"{operation} failed: 0x{ret:08x}")

    def input_ptr(self, name):
        ptr = self.ffi.new("void **")
        size = self.ffi.new("uint64_t *")
        self.check(
            self.lib.axclrtEngineGetInputBufferByIndex(
                self.s._io[0], self.input_indices[name], ptr, size
            ),
            f"GetInputBuffer({name})",
        )
        return ptr[0], int(size[0])

    def output_ptr(self, name):
        ptr = self.ffi.new("void **")
        size = self.ffi.new("uint64_t *")
        self.check(
            self.lib.axclrtEngineGetOutputBufferByIndex(
                self.s._io[0], self.output_indices[name], ptr, size
            ),
            f"GetOutputBuffer({name})",
        )
        return ptr[0], int(size[0])

    def upload(self, name, value):
        value = np.ascontiguousarray(value)
        ptr, size = self.input_ptr(name)
        if value.nbytes > size:
            raise ValueError(f"{name}: {value.nbytes} > {size}")
        self.check(
            self.lib.axclrtMemcpy(
                ptr,
                self.ffi.cast("void *", value.ctypes.data),
                value.nbytes,
                self.lib.AXCL_MEMCPY_HOST_TO_DEVICE,
            ),
            f"Upload({name})",
        )

    def download(self, name, group):
        meta = next(item for item in self.s.get_outputs(group) if item.name == name)
        ptr, size = self.output_ptr(name)
        value = np.empty(meta.shape, dtype=meta.dtype)
        if value.nbytes > size:
            raise ValueError(f"{name}: {value.nbytes} > {size}")
        self.check(
            self.lib.axclrtMemcpy(
                self.ffi.cast("void *", value.ctypes.data),
                ptr, value.nbytes,
                self.lib.AXCL_MEMCPY_DEVICE_TO_HOST,
            ),
            f"Download({name})",
        )
        return value

    def execute(self, group):
        self.check(
            self.lib.axclrtSetCurrentContext(self.s._thread_context[0]),
            "SetCurrentContext",
        )
        self.check(
            self.lib.axclrtEngineExecute(
                self.s._model_id[0], self.s._context_id[0],
                group, self.s._io[0]
            ),
            "Execute",
        )

    def copy_cache_slot(self, output_name, input_name, position, source=0):
        source_ptr, source_size = self.output_ptr(output_name)
        destination_ptr, destination_size = self.input_ptr(input_name)
        bytes_per_token = KV_DIM * np.dtype(BF16).itemsize
        source_offset = source * bytes_per_token
        destination_offset = position * bytes_per_token
        if (
            source_offset + bytes_per_token > source_size
            or destination_offset + bytes_per_token > destination_size
        ):
            raise ValueError("K/V buffer bounds check failed")
        source_ptr = self.ffi.cast("char *", source_ptr) + source_offset
        destination_ptr = self.ffi.cast("char *", destination_ptr) + destination_offset
        self.check(
            self.lib.axclrtMemcpy(
                destination_ptr, source_ptr, bytes_per_token,
                self.lib.AXCL_MEMCPY_DEVICE_TO_DEVICE,
            ),
            f"Copy {output_name} cache slot",
        )

    def prefill(self, feed, count):
        for name, value in feed.items():
            self.upload(name, value)
        self.execute(1)
        empty = np.zeros((1, KV_LEN, KV_DIM), dtype=BF16)
        self.upload("K_cache", empty)
        self.upload("V_cache", empty)
        for position in range(count):
            self.copy_cache_slot("K_cache_out", "K_cache", position, position)
            self.copy_cache_slot("V_cache_out", "V_cache", position, position)
        return self.download("output", 1)

    def decode(self, feed, position):
        for name, value in feed.items():
            if name not in ("K_cache", "V_cache"):
                self.upload(name, value)
        self.execute(0)
        self.copy_cache_slot("K_cache_out", "K_cache", position)
        self.copy_cache_slot("V_cache_out", "V_cache", position)
        return self.download("output", 0)


class Qwen7B:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL, local_files_only=True
        )
        self.valid_ids = np.array(sorted({
            token_id for token_id in self.tokenizer.get_vocab().values()
            if 0 <= token_id < VOCAB
        }))
        self.embeddings = np.memmap(
            MODEL / "model.embed_tokens.weight.bfloat16.bin",
            mode="r", dtype=np.uint16, shape=(VOCAB, HIDDEN)
        )
        self.npu = {}
        self.head = None
        self.k = np.zeros((LAYERS, 1, KV_LEN, KV_DIM), dtype=BF16)
        self.v = np.zeros_like(self.k)
        self.position = 0

    def load(self):
        cmm = [{"stage": "before", **system_metrics()}]
        for layer in range(LAYERS):
            session = load_model(
                MODEL / f"qwen2_p128_l{layer}_together.axmodel"
            )
            self.npu[layer] = PersistentKVSession(session)
            cmm.append({
                "stage": f"layer_{layer}",
                **system_metrics(),
            })
        self.head = load_model(MODEL / "qwen2_post.axmodel")
        cmm.append({"stage": "head", **system_metrics()})
        if cmm[-1]["cmm_mib"] > 7040 - 512:
            raise RuntimeError(
                f"7B load safety gate failed: {cmm[-1]['cmm_mib']} MiB"
            )
        return cmm

    def reset(self):
        self.k.fill(0)
        self.v.fill(0)
        self.position = 0

    def embed(self, ids):
        return np.array(self.embeddings[ids], copy=True).view(BF16)

    def head_run(self, hidden):
        value = self.head.run(
            None,
            {"input": np.ascontiguousarray(hidden.reshape(1, 1, HIDDEN))},
            shape_group=0,
        )[0]
        return np.asarray(value.reshape(VOCAB), dtype=np.float32)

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
        for layer in range(LAYERS):
            hidden = self.npu[layer].prefill({
                "K_cache": np.zeros((1, 1, HIDDEN), dtype=BF16),
                "V_cache": np.zeros((1, 1, HIDDEN), dtype=BF16),
                "indices": indices,
                "input": np.ascontiguousarray(hidden),
                "mask": mask,
            }, count)
        self.position = count
        return self.head_run(np.asarray(hidden[0, count - 1], dtype=BF16))

    def decode(self, token):
        if self.position >= KV_LEN:
            raise RuntimeError("context capacity reached")
        hidden = self.embed([token]).reshape(1, 1, HIDDEN)
        indices = np.array([[self.position]], dtype=np.uint32)
        mask = np.full((1, 1, KV_LEN + 1), -65536, dtype=BF16)
        mask[:, :, :self.position] = 0
        mask[:, :, -1] = 0
        for layer in range(LAYERS):
            hidden = self.npu[layer].decode({
                "K_cache": self.k[layer],
                "V_cache": self.v[layer],
                "indices": indices,
                "input": np.ascontiguousarray(hidden),
                "mask": mask,
            }, self.position)
        self.position += 1
        return self.head_run(np.asarray(hidden.reshape(HIDDEN), dtype=BF16))

    def generate(self, prompt, limit, run_id):
        self.reset()
        text = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "You are a Python coding assistant."},
                {"role": "user", "content": prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = np.asarray(self.tokenizer.encode(
            text, add_special_tokens=False
        ))
        metrics_before = system_metrics()
        started = time.perf_counter()
        prefill_started = time.perf_counter()
        logits = self.prefill(ids)
        prefill_seconds = time.perf_counter() - prefill_started
        generated = []
        decode_times = []
        first_token_seconds = None
        stop_ids = {self.tokenizer.eos_token_id, 151643, 151645}
        for _ in range(limit):
            token = int(self.valid_ids[np.argmax(logits[self.valid_ids])])
            if first_token_seconds is None:
                first_token_seconds = time.perf_counter() - started
            if token in stop_ids:
                break
            generated.append(token)
            if len(generated) >= limit:
                break
            decode_started = time.perf_counter()
            logits = self.decode(token)
            decode_times.append(time.perf_counter() - decode_started)
        result = {
            "run": run_id,
            "prompt": prompt,
            "prompt_tokens": len(ids),
            "response": self.tokenizer.decode(
                generated, skip_special_tokens=True
            ),
            "token_ids": generated,
            "prefill_seconds": prefill_seconds,
            "time_to_first_token_seconds": first_token_seconds,
            "decode_seconds": decode_times,
            "decode_stats": {
                "mean_seconds": (
                    float(np.mean(decode_times)) if decode_times else None
                ),
                "median_seconds": (
                    float(np.median(decode_times)) if decode_times else None
                ),
                "p95_seconds": (
                    float(np.percentile(decode_times, 95))
                    if decode_times else None
                ),
                "sustained_tokens_per_second": (
                    float(1.0 / np.mean(decode_times))
                    if decode_times else None
                ),
            },
            "metrics_before": metrics_before,
            "metrics_after": system_metrics(),
            "cmm_mib": cmm_used(),
            "position": self.position,
        }
        (RESULTS / f"qwen7b_{run_id}.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        print(json.dumps(result, indent=2))
        return result

    def close(self):
        for persistent in self.npu.values():
            close_model(persistent.session)
        self.npu.clear()
        if self.head is not None:
            close_model(self.head)
            self.head = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    model = Qwen7B()
    try:
        load_started = time.perf_counter()
        loading = model.load()
        load_seconds = time.perf_counter() - load_started
        print(json.dumps({
            "load_seconds": load_seconds,
            "load_cmm": loading,
            "layers": len(model.npu),
        }, indent=2))
        results = []
        for index in range(args.repeat):
            results.append(model.generate(
                PROMPT, args.max_new_tokens,
                f"{datetime.now():%Y%m%d_%H%M%S}_r{index + 1}",
            ))
    finally:
        model.close()
        cleanup = system_metrics()
        print(json.dumps({"after_cleanup": cleanup}, indent=2))
        _axclrt._finalize_axclrt()
        atexit.unregister(_axclrt._finalize_axclrt)
        _axclrt._all_model_instances.clear()
        gc.collect()


if __name__ == "__main__":
    main()
