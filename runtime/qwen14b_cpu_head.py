import argparse
import atexit
import gc
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import ml_dtypes
import axengine as axe
from axengine import _axclrt
from transformers import AutoTokenizer
from runtime.cpu_head_int4 import CPUHeadINT4

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/qwen_coder_14b_s4_ctx1024"

LAYERS = 48
HIDDEN = 5120
VOCAB = 152064
KV_DIM = 1024
KV_LEN = 1023
PREFILL = 128

BF16 = ml_dtypes.bfloat16
PROVIDERS = ["AXCLRTExecutionProvider"]

PROMPT = (
    "Write a Python function add_numbers(a, b) "
    "that returns their sum. Output only code."
)

# Explicit session ownership for this standalone runtime.
_axclrt.AXCLRTSession.__del__ = lambda self: None



_last_smi = 0.0


def cmm_used():
    global _last_smi

    delay = 1.0 - (time.monotonic() - _last_smi)
    if delay > 0:
        time.sleep(delay)

    for attempt in range(10):
        try:
            result = subprocess.run(
                ["/usr/bin/axcl/axcl-smi"],
                capture_output=True,
                text=True,
                timeout=10
            )

            _last_smi = time.monotonic()

            match = re.search(
                r"(\d+)\s*MiB\s*/\s*7040\s*MiB",
                result.stdout
            )

            if result.returncode == 0 and match:
                return int(match.group(1))

            print(
                f"CMM query retry {attempt + 1}/10",
                flush=True
            )

        except subprocess.TimeoutExpired:
            print("CMM query timed out; retrying")

        time.sleep(2)

    raise RuntimeError(
        "Cannot determine CMM usage after 10 attempts"
    )


def load_model(name):
    return axe.InferenceSession(
        str(MODEL / name),
        providers=PROVIDERS
    )


def close_model(session):
    inner = session._sess
    inner._unload()

    if inner in _axclrt._all_model_instances:
        _axclrt._all_model_instances.remove(inner)


def layer_name(i):
    return f"qwen2_p128_l{i}_together.axmodel"


def execute(session, feed, group):
    values = session.run(
        None, feed, shape_group=group
    )

    outputs = {
        meta.name: np.array(value, copy=True)
        for meta, value in zip(
            session.get_outputs(group), values
        )
    }

    for name, value in outputs.items():
        if not np.isfinite(value).all():
            raise RuntimeError(
                f"Nonfinite output: {name}"
            )

    return outputs


def cache_output(outputs, prefix, length):
    candidates = [
        value
        for name, value in outputs.items()
        if name.lower().startswith(prefix)
        and value.shape == (1, length, KV_DIM)
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            f"Cannot identify {prefix} cache: "
            f"{list(outputs)}"
        )

    return candidates[0]


class PagedLLM:
    def __init__(self):
        self.resident = {}
        self.head = None

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL / "tokenizer",
            local_files_only=True
        )

        self.valid_ids = np.array(sorted({
            i for i in self.tokenizer.get_vocab().values()
            if 0 <= i < VOCAB
        }))

        self.embeddings = np.memmap(
            MODEL / "model.embed_tokens.weight.bfloat16.bin",
            mode="r",
            dtype=np.uint16,
            shape=(VOCAB, HIDDEN)
        )

        shape = (LAYERS, 1, KV_LEN, KV_DIM)

        self.k = np.zeros(shape, dtype=BF16)
        self.v = np.zeros(shape, dtype=BF16)

        self.position = 0

        print(
            "Host KV cache MiB:",
            (self.k.nbytes + self.v.nbytes) / 2**20
        )

    def load_resident(self, target):
        print("Initial CMM:", cmm_used(), "MiB")

        self.cpu_head = CPUHeadINT4(threads=2)
        self.head_validated = False
        print("CPU INT4 head ready:", cmm_used(), "MiB")

        for i in range(target):
            # Leave room for paged layers and a safety margin.
            if cmm_used() + 180 > 6500:
                print("Reached resident memory budget")
                break

            self.resident[i] = load_model(layer_name(i))

            print(
                f"Resident layer {i + 1}: "
                f"CMM={cmm_used()} MiB",
                flush=True
            )

        print("Resident layers:", len(self.resident))
        print("Paged layers:", LAYERS - len(self.resident))

    def reset_cache(self):
        self.k.fill(0)
        self.v.fill(0)
        self.position = 0

        print(
            "KV cache reset; resident layers:",
            len(self.resident)
        )

    def embed(self, ids):
        return np.array(
            self.embeddings[ids],
            copy=True
        ).view(BF16)

    def run_layer(self, i, feed, group):
        if i in self.resident:
            return execute(
                self.resident[i], feed, group
            )

        session = load_model(layer_name(i))

        try:
            return execute(session, feed, group)
        finally:
            close_model(session)
            del session

    def logits(self, hidden):
        start = time.perf_counter()
        logits = self.cpu_head.run(hidden)
        elapsed = time.perf_counter() - start

        assert logits.size == VOCAB
        assert np.isfinite(logits).all()

        print(f"CPU head: {elapsed*1000:.3f} ms")

        if not self.head_validated:
            np.savez(
                ROOT / "benchmarks/cpu_head_first_logits.npz",
                hidden=hidden.astype(np.float32),
                logits=logits
            )
            self.head_validated = True

        return logits

    def prefill(self, ids):
        n = len(ids)

        assert 0 < n <= PREFILL
        assert self.position == 0

        hidden = np.zeros(
            (1, PREFILL, HIDDEN), dtype=BF16
        )

        hidden[0, :n] = self.embed(ids)

        indices = np.arange(
            PREFILL, dtype=np.uint32
        ).reshape(1, PREFILL)

        mask = np.full(
            (1, PREFILL, PREFILL),
            -65536,
            dtype=BF16
        )

        for i in range(PREFILL):
            mask[0, i, :i + 1] = 0

        for i in range(LAYERS):
            feed = {
                "K_cache": np.zeros(
                    (1, 1, HIDDEN), dtype=BF16
                ),
                "V_cache": np.zeros(
                    (1, 1, HIDDEN), dtype=BF16
                ),
                "indices": indices,
                "input": np.ascontiguousarray(hidden),
                "mask": mask
            }

            out = self.run_layer(i, feed, 1)

            self.k[i, :, :n, :] = cache_output(
                out, "k", PREFILL
            )[:, :n, :]

            self.v[i, :, :n, :] = cache_output(
                out, "v", PREFILL
            )[:, :n, :]

            hidden = out["output"]

            if (i + 1) % 8 == 0:
                print(f"Prefill: {i + 1}/48")

        self.position = n

        return self.logits(
            hidden[:, n - 1:n, :]
        )

    def decode(self, token):
        pos = self.position

        if pos >= KV_LEN:
            raise RuntimeError("KV capacity reached")

        hidden = self.embed([token]).reshape(
            1, 1, HIDDEN
        )

        indices = np.array(
            [[pos]], dtype=np.uint32
        )

        mask = np.full(
            (1, 1, KV_LEN + 1),
            -65536,
            dtype=BF16
        )

        mask[:, :, :pos] = 0
        mask[:, :, -1] = 0

        for i in range(LAYERS):
            feed = {
                "K_cache": self.k[i],
                "V_cache": self.v[i],
                "indices": indices,
                "input": np.ascontiguousarray(hidden),
                "mask": mask
            }

            out = self.run_layer(i, feed, 0)

            self.k[i, :, pos:pos + 1, :] = (
                cache_output(out, "k", 1)
            )

            self.v[i, :, pos:pos + 1, :] = (
                cache_output(out, "v", 1)
            )

            hidden = out["output"]

        self.position += 1

        return self.logits(hidden)

    def generate(self, prompt, limit, run_id):
        self.reset_cache()

        messages = [
            {
                "role": "system",
                "content": "You are a Python coding assistant."
            },
            {"role": "user", "content": prompt}
        ]

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        ids = self.tokenizer.encode(
            text,
            add_special_tokens=False
        )

        ids = np.asarray(ids, dtype=np.int64)

        assert ids.ndim == 1
        assert len(ids) > 0
        assert np.all(ids >= 0)
        assert np.all(ids < VOCAB)

        print("Prompt tokens:", len(ids))
        print("Prompt IDs:", ids.tolist())

        if len(ids) > PREFILL:
            raise ValueError("Prompt exceeds 128 tokens")

        if len(ids) + limit > KV_LEN:
            raise ValueError("Context capacity exceeded")

        start = time.perf_counter()

        logits = self.prefill(ids)

        print(
            "Prefill seconds:",
            time.perf_counter() - start
        )

        reference = (
            ROOT / "benchmarks/qwen14b_first_token.npz"
        )

        if reference.exists():
            with np.load(reference) as ref:
                if np.array_equal(
                    ids, ref["prompt_ids"]
                ):
                    expected = int(
                        ref["token_id"].item()
                    )

                    actual = int(
                        self.valid_ids[
                            np.argmax(
                                logits[self.valid_ids]
                            )
                        ]
                    )

                    print(
                        "First-token reference:",
                        expected,
                        "actual:", actual
                    )

                    if actual != expected:
                        raise RuntimeError(
                            "First-token regression"
                        )

        generated = []
        timings = []

        stop_ids = {
            self.tokenizer.eos_token_id,
            151643,
            151645
        }

        for step in range(limit):
            token = int(
                self.valid_ids[
                    np.argmax(logits[self.valid_ids])
                ]
            )

            if token in stop_ids:
                print("EOS reached")
                break

            generated.append(token)

            response = self.tokenizer.decode(
                generated,
                skip_special_tokens=True
            )

            print(
                f"Token {step + 1}/{limit}: "
                f"{token}, position={self.position}, "
                f"CMM={cmm_used()} MiB",
                flush=True
            )

            print("Response so far:", repr(response))

            result = {
                "run": run_id,
                "prompt": prompt,
                "response": response,
                "token_ids": generated,
                "decode_seconds": timings,
                "resident_layers": len(self.resident),
                "position": self.position
            }

            path = (
                ROOT / "benchmarks" /
                f"qwen14b_paged_run{run_id}.json"
            )

            path.write_text(
                json.dumps(result, indent=2)
            )

            if step + 1 == limit:
                break

            t = time.perf_counter()
            logits = self.decode(token)
            elapsed = time.perf_counter() - t
            timings.append(elapsed)

            print(
                f"Decode: {elapsed:.3f}s "
                f"({1 / elapsed:.4f} tok/s)",
                flush=True
            )

        print("\n=== GENERATED RESPONSE ===")
        print(self.tokenizer.decode(
            generated,
            skip_special_tokens=True
        ))

        print("Total seconds:", time.perf_counter() - start)

        return generated

    def close(self):
        for session in self.resident.values():
            close_model(session)

        self.resident.clear()

        if self.head is not None:
            close_model(self.head)
            self.head = None


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--resident-layers", type=int, default=35
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=24
    )
    parser.add_argument(
        "--repeat", type=int, default=1
    )
    parser.add_argument(
        "--prompt", default=PROMPT
    )

    args = parser.parse_args()

    llm = None

    try:
        llm = PagedLLM()
        llm.load_resident(args.resident_layers)

        baseline = None

        for run in range(1, args.repeat + 1):
            print(f"\n=== GENERATION RUN {run} ===")

            tokens = llm.generate(
                args.prompt,
                args.max_new_tokens,
                run
            )

            if baseline is None:
                baseline = tokens
            else:
                print(
                    "Reset reproducibility:",
                    "PASS" if tokens == baseline
                    else "FAIL"
                )

    finally:
        try:
            if llm is not None:
                llm.close()
        finally:
            _axclrt._finalize_axclrt()
            atexit.unregister(
                _axclrt._finalize_axclrt
            )
            _axclrt._all_model_instances.clear()
            gc.collect()

            subprocess.run(
                ["/usr/bin/axcl/axcl-smi"]
            )


if __name__ == "__main__":
    main()
