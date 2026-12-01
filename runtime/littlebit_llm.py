import argparse
import time
from pathlib import Path

import numpy as np
import axengine as axe
from transformers import AutoTokenizer

ROOT = Path.home() / "dev/littlebit.axcl"
MODEL = ROOT / "models/qwen_coder_05b_s4_ctx1024"

LAYERS = 24
HIDDEN = 896
KV_DIM = 128
KV_LEN = 1023
PREFILL = 128
VOCAB = 151936
MASK_VALUE = -65536

PROVIDERS = ["AXCLRTExecutionProvider"]


class AxeraLLM:

    def __init__(self):
        start = time.perf_counter()

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(MODEL / "tokenizer"),
            local_files_only=True
        )

        self.valid_ids = np.array(
            sorted(set(self.tokenizer.get_vocab().values())),
            dtype=np.int64
        )

        self.valid_ids = self.valid_ids[
            (self.valid_ids >= 0) &
            (self.valid_ids < VOCAB)
        ]

        self.embedding = np.memmap(
            MODEL / "model.embed_tokens.weight.bfloat16.bin",
            dtype=np.uint16,
            mode="r",
            shape=(VOCAB, HIDDEN)
        )

        self.layers = []

        print("\nLoading transformer layers...")

        for i in range(LAYERS):
            session = axe.InferenceSession(
                str(MODEL / f"qwen2_p128_l{i}_together.axmodel"),
                providers=PROVIDERS
            )

            self.layers.append(session)
            print(f"Layer {i+1}/{LAYERS} loaded", flush=True)

        print("\nLoading output projection...")

        self.post = axe.InferenceSession(
            str(MODEL / "qwen2_post.axmodel"),
            providers=PROVIDERS
        )

        self.dtype = np.dtype(
            self.layers[0].get_inputs(0)[0].dtype
        )

        self.reset()

        print(
            f"\nModel loaded in "
            f"{time.perf_counter()-start:.2f} seconds"
        )

    def reset(self):
        self.k_cache = np.zeros(
            (LAYERS, 1, KV_LEN, KV_DIM),
            dtype=self.dtype
        )

        self.v_cache = np.zeros_like(self.k_cache)
        self.position = 0

    def embed(self, ids):
        ids = np.asarray(ids, dtype=np.int64)

        return np.array(
            self.embedding[ids],
            copy=True
        ).view(self.dtype)

    def make_feed(self, session, group):
        return {
            t.name: np.zeros(t.shape, dtype=t.dtype)
            for t in session.get_inputs(group)
        }

    def run_layer(self, session, feed, group):
        outputs = session.run(
            None,
            feed,
            shape_group=group
        )

        return {
            t.name: np.array(v, copy=True)
            for t, v in zip(
                session.get_outputs(group),
                outputs
            )
        }

    def logits(self, hidden):
        values = self.post.run(
            None,
            {"input": np.ascontiguousarray(hidden)}
        )

        logits = values[0].reshape(-1).astype(np.float32)

        if not np.isfinite(logits).all():
            raise RuntimeError("Non-finite logits")

        return logits

    def prefill(self, ids):
        n = len(ids)

        if not 1 <= n <= PREFILL:
            raise ValueError("Initial prefill requires 1-128 tokens")

        if self.position != 0:
            raise RuntimeError("Prefill requires an empty cache")

        hidden = np.zeros(
            (1, PREFILL, HIDDEN),
            dtype=self.dtype
        )

        hidden[0, :n] = self.embed(ids)

        indices = np.arange(
            PREFILL, dtype=np.uint32
        ).reshape(1, PREFILL)

        mask = np.full(
            (1, PREFILL, PREFILL),
            MASK_VALUE,
            dtype=self.dtype
        )

        for i in range(PREFILL):
            mask[0, i, :i+1] = 0

        for i, session in enumerate(self.layers):
            feed = self.make_feed(session, 1)

            feed["input"] = hidden
            feed["indices"] = indices
            feed["mask"] = mask

            result = self.run_layer(session, feed, 1)

            self.k_cache[i, 0, :n] = (
                result["K_cache_out"][0, :n]
            )

            self.v_cache[i, 0, :n] = (
                result["V_cache_out"][0, :n]
            )

            hidden = result["output"]

        self.position = n

        return self.logits(
            hidden[:, n-1:n, :]
        )

    def decode(self, token):
        pos = self.position

        if pos > KV_LEN:
            raise RuntimeError("Context capacity exceeded")

        hidden = self.embed([token]).reshape(
            1, 1, HIDDEN
        )

        indices = np.array(
            [[pos]], dtype=np.uint32
        )

        mask = np.full(
            (1, 1, KV_LEN + 1),
            MASK_VALUE,
            dtype=self.dtype
        )

        # Previous tokens occupy the start of the cache.
        mask[0, 0, :pos] = 0

        # Current token occupies the final attention slot.
        mask[0, 0, -1] = 0

        for i, session in enumerate(self.layers):
            feed = {
                "K_cache": self.k_cache[i],
                "V_cache": self.v_cache[i],
                "indices": indices,
                "input": hidden,
                "mask": mask
            }

            result = self.run_layer(session, feed, 0)

            if pos < KV_LEN:
                self.k_cache[i, 0, pos] = (
                    result["K_cache_out"][0, 0]
                )

                self.v_cache[i, 0, pos] = (
                    result["V_cache_out"][0, 0]
                )

            hidden = result["output"]

        self.position += 1

        return self.logits(hidden)

    def select_token(self, logits):
        return int(
            self.valid_ids[
                np.argmax(logits[self.valid_ids])
            ]
        )

    def tokenize(self, prompt):
        messages = [
            {
                "role": "system",
                "content": "You are a Python coding assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ]

        result = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True
        )

        if isinstance(result, (list, tuple)):
            return list(result)

        return list(result["input_ids"])

    def generate(self, prompt, max_new_tokens=64,
                 use_prefill=True):

        self.reset()
        ids = self.tokenize(prompt)

        print(f"\nPrompt tokens: {len(ids)}")
        print(f"Accelerated prefill: {use_prefill}")

        if not ids or len(ids) > KV_LEN + 1:
            raise ValueError("Invalid prompt length")

        start = time.perf_counter()

        if use_prefill:
            n = min(len(ids), PREFILL)
            logits = self.prefill(ids[:n])

            for token in ids[n:]:
                logits = self.decode(token)
        else:
            for token in ids:
                logits = self.decode(token)

        prefill_time = time.perf_counter() - start

        print(f"Prompt processing: {prefill_time:.3f} s")
        print(
            f"Prompt throughput: "
            f"{len(ids)/prefill_time:.2f} tokens/s"
        )

        generated = []
        decode_times = []

        stop_ids = {
            self.tokenizer.eos_token_id,
            151643,
            151645
        }

        print("\n=== GENERATED RESPONSE ===\n")

        previous = ""

        for step in range(max_new_tokens):
            token = self.select_token(logits)

            if token in stop_ids:
                break

            generated.append(token)

            text = self.tokenizer.decode(
                generated,
                skip_special_tokens=True
            )

            # Stream complete UTF-8 text where possible.
            if "\ufffd" not in text and text.startswith(previous):
                print(
                    text[len(previous):],
                    end="",
                    flush=True
                )
                previous = text

            if (
                step + 1 >= max_new_tokens
                or self.position > KV_LEN
            ):
                break

            t = time.perf_counter()
            logits = self.decode(token)
            decode_times.append(time.perf_counter() - t)

        print("\n\n=== PERFORMANCE ===")
        print("Generated tokens:", len(generated))
        print("Context position:", self.position)

        if decode_times:
            total = sum(decode_times)

            print(
                f"Mean decode latency: "
                f"{1000*np.mean(decode_times):.2f} ms"
            )

            print(
                f"Decode throughput: "
                f"{len(decode_times)/total:.2f} tokens/s"
            )

        print("\n=== FINAL RESPONSE ===")
        print(
            self.tokenizer.decode(
                generated,
                skip_special_tokens=True
            )
        )

        return generated


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prompt",
        default="Write a Python function to add two numbers."
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64
    )

    parser.add_argument(
        "--decode-only",
        action="store_true"
    )

    args = parser.parse_args()

    llm = AxeraLLM()

    try:
        llm.generate(
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            use_prefill=not args.decode_only
        )
    finally:
        import gc

        print("\nReleasing NPU sessions...")

        llm.post = None
        llm.layers.clear()

        del llm

        import atexit
        from axengine import _axclrt

        # Unload all registered models and finalize AXCL.
        _axclrt._finalize_axclrt()

        # Prevent duplicate finalization at process exit.
        atexit.unregister(_axclrt._finalize_axclrt)

        # Release registered sessions while globals are valid.
        def finalized_session_del(self):
            pass

        _axclrt.AXCLRTSession.__del__ = finalized_session_del
        _axclrt._all_model_instances.clear()

        gc.collect()

        print("Cleanup complete")
