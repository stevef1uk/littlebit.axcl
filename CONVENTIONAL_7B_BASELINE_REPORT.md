# Conventional Qwen2.5-Coder-7B-Instruct Baseline

Date: 2026-12-02

## Deployment

The isolated runtime `runtime/qwen7b_persistent_kv.py` loaded all 28
transformer AXModels and the separate S8 NPU output head from
`models/qwen_coder_7b_s4_ctx2048/`.

- Hidden size: 3584
- KV width: 512
- KV capacity: 2047
- Prefill length: 128
- Persistent device-side K/V retained between decode calls
- CMM after loading: **4354 MiB**
- CMM headroom against 7040 MiB: **2686 MiB**
- CMM after cleanup: **18 MiB**
- Load time: **97.6 s** on the successful 64-token run

The implementation uses the measured AXModel signatures rather than the
14B dimensions. The tokenizer and BF16 embedding table are loaded from the
7B artifact directory.

## Coding smoke test

Prompt: `Write a Python function add_numbers(a, b) that returns their sum. Output only code.`

The 8-token run produced the expected code prefix:

```text
```python
def add_numbers(a,
```

The 64-token run produced the complete expected response:

```python
def add_numbers(a, b):
    return a + b
```

## Measured performance

| Run | Prompt tokens | TTFT | Prefill | Decode mean | Decode throughput | CMM |
|---|---:|---:|---:|---:|---:|---:|
| 8-token smoke | 39 | 1.566 s | 1.565 s | 265.4 ms | 3.767 tok/s | 4354 MiB |
| 64-token coding | 39 | 1.571 s | 1.571 s | 268.8 ms | 3.721 tok/s | 4354 MiB |

The 64-token request terminated naturally after 17 generated tokens because
the model emitted its end marker after completing the function.

Host RAM remained approximately 0.8–1.0 GiB used during the run, with about
191 MiB swap reported. NPU temperature remained 43–44 C, CPU temperature
remained approximately 47–51 C, and `vcgencmd get_throttled` remained
`0x0`. The AXCL `/tmp/axcl/axcl_logs.txt` permission warning was nonfatal.

## Result

This is a working fully NPU-resident conventional 7B baseline. It exceeds
the 3 tok/s initial usability target while preserving the expected coding
smoke-test output. The accepted 14B runtime and its artifacts were not
modified.
