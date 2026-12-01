import gc
import atexit
import time
import subprocess
from pathlib import Path

import numpy as np
import ml_dtypes
import axengine as axe
from axengine import _axclrt
from transformers import AutoTokenizer

MODEL = Path("models/qwen_coder_14b_s4_ctx1024")

LAYERS = 48
HIDDEN = 5120
VOCAB = 152064
PREFILL = 128
BF16 = ml_dtypes.bfloat16

PROVIDERS = ["AXCLRTExecutionProvider"]

PROMPT = (
    "Write a Python function add_numbers(a, b) "
    "that returns their sum. Output only code."
)

def smi():
    subprocess.run(["/usr/bin/axcl/axcl-smi"])

def load_model(name):
    return axe.InferenceSession(
        str(MODEL / name),
        providers=PROVIDERS
    )

def unload_model(session):
    inner = session._sess
    inner._unload()
    # Leave registry removal to the original destructor.
    _axclrt._all_model_instances.remove(inner)

# Explicit lifetime management for this standalone process.
# Prevent the destructor from repeating our manual cleanup.
_axclrt.AXCLRTSession.__del__ = lambda self: None

def execute(name, feed, group):
    start = time.perf_counter()
    session = load_model(name)
    loaded = time.perf_counter()

    try:
        values = session.run(
            None,
            feed,
            shape_group=group
        )

        outputs = {
            meta.name: np.array(value, copy=True)
            for meta, value in zip(
                session.get_outputs(group),
                values
            )
        }

        for key, value in outputs.items():
            assert np.isfinite(
                value.astype(np.float32)
            ).all(), key

        executed = time.perf_counter()

    finally:
        unload_model(session)
        del session
        gc.collect()

    finished = time.perf_counter()

    print(
        f"{name}: "
        f"load={loaded-start:.3f}s "
        f"run={1000*(executed-loaded):.2f}ms "
        f"release={finished-executed:.3f}s",
        flush=True
    )

    return outputs

def main():
    start = time.perf_counter()

    print("=== QWEN 14B S4 FIRST TOKEN ===")
    smi()

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL / "tokenizer",
        local_files_only=True
    )

    messages = [
        {
            "role": "system",
            "content": "You are a Python coding assistant."
        },
        {
            "role": "user",
            "content": PROMPT
        }
    ]

    ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True
    )

    if not isinstance(ids, list):
        ids = ids["input_ids"]

    n = len(ids)

    assert 0 < n <= PREFILL
    assert min(ids) >= 0
    assert max(ids) < VOCAB

    print("Prompt:", PROMPT)
    print("Prompt tokens:", n)
    print("Token IDs:", ids)

    embeddings = np.memmap(
        MODEL / "model.embed_tokens.weight.bfloat16.bin",
        dtype=np.uint16,
        mode="r",
        shape=(VOCAB, HIDDEN)
    )

    hidden = np.zeros(
        (1, PREFILL, HIDDEN),
        dtype=BF16
    )

    hidden[0, :n] = np.array(
        embeddings[ids],
        copy=True
    ).view(BF16)

    indices = np.arange(
        PREFILL,
        dtype=np.uint32
    ).reshape(1, PREFILL)

    mask = np.full(
        (1, PREFILL, PREFILL),
        -65536,
        dtype=BF16
    )

    for i in range(PREFILL):
        mask[0, i, :i+1] = 0

    print("\n=== TRANSFORMER PREFILL ===")

    for layer in range(LAYERS):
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

        result = execute(
            f"qwen2_p128_l{layer}_together.axmodel",
            feed,
            group=1
        )

        hidden = result["output"]

        assert hidden.shape == (
            1, PREFILL, HIDDEN
        )

        rms = np.sqrt(np.mean(
            hidden[0, :n].astype(np.float32)**2
        ))

        print(
            f"Layer {layer+1}/{LAYERS}: "
            f"RMS={rms:.6f}",
            flush=True
        )

        if layer in (0, 7, 15, 23, 31, 39, 47):
            smi()

    print("\n=== OUTPUT HEAD ===")

    result = execute(
        "qwen2_post.axmodel",
        {
            "input": np.ascontiguousarray(
                hidden[:, n-1:n, :]
            )
        },
        group=0
    )

    logits = result["output"].astype(
        np.float32
    ).reshape(-1)

    assert logits.size == VOCAB

    valid_ids = np.array(sorted({
        i for i in tokenizer.get_vocab().values()
        if 0 <= i < VOCAB
    }), dtype=np.int64)

    valid_logits = logits[valid_ids]

    probs = np.exp(
        valid_logits.astype(np.float64)
        - valid_logits.max()
    )
    probs /= probs.sum()

    top = np.argsort(probs)[-10:][::-1]

    print("\n=== TOP 10 NEXT TOKENS ===")

    for rank, idx in enumerate(top, 1):
        token = int(valid_ids[idx])
        text = tokenizer.decode([token])

        print(
            f"{rank:2d}. ID={token:6d} "
            f"logit={logits[token]:9.4f} "
            f"prob={probs[idx]:.6f} "
            f"text={text!r}"
        )

    winner = int(valid_ids[top[0]])

    print("\n=== FIRST GENERATED TOKEN ===")
    print("Token ID:", winner)
    print("Text:", repr(tokenizer.decode([winner])))

    np.savez(
        "benchmarks/qwen14b_first_token.npz",
        prompt_ids=np.array(ids),
        logits=logits,
        token_id=winner
    )

    print("Total seconds:", time.perf_counter()-start)
    print("FULL 48-LAYER FORWARD PASS COMPLETE")

try:
    main()
finally:
    _axclrt._finalize_axclrt()
    atexit.unregister(_axclrt._finalize_axclrt)
    _axclrt._all_model_instances.clear()
    gc.collect()
    print("\n=== FINAL DEVICE MEMORY ===")
    smi()
