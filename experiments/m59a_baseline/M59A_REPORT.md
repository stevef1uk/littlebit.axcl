# M59A Stage 1 Baseline Capture

## Result

**BLOCKED before model construction.** No lifecycle, memory, or correctness
baseline was captured.

The unchanged persistent runtime failed while constructing `PersistentHybrid`:

```text
FileNotFoundError: [Errno 2] No such file or directory:
/home/stevef/dev/littlebit.axcl/models/qwen_coder_14b_s4_ctx1024/
model.embed_tokens.weight.bfloat16.bin
```

The target directory contains tokenizer files but not the required 14B model
embedding or layer assets. The failure occurred before `load_npu()`, so no
AX8850 model sessions were loaded and no inference was run.

## Stage availability

| Stage | Result |
|---|---|
| Before model construction | Not persisted; harness entered this stage, then construction failed |
| After `PersistentHybrid()` construction | Unavailable |
| After `load_npu()` | Unavailable |
| After prefill | Unavailable |
| After representative decode | Unavailable |
| After maximum-context decode | Unavailable |
| After reset | Unavailable |
| After cleanup | Unavailable as a lifecycle measurement |

The post-failure AXCL-SMI check measured **18 MiB / 7040 MiB CMM**, with no
process listed, confirming that the failed attempt did not leave NPU sessions
resident. This is cleanup verification, not a lifecycle baseline measurement.

## Preserved evidence

- `capture_baseline.py`: isolated, measurement-only harness.
- `provenance.json`: local Git commit, worktree status and runtime hashes.
- `remote_persistent_capture.log`: raw target failure log.

The target runtime files matched the local files before execution:

- `runtime/qwen14b_hybrid_cpu.py`
- `runtime/qwen14b_hybrid_persistent_kv.py`

No runtime, model, configuration or existing evidence was modified.

## Recommendation

Do not implement the host K/V allocation change from this attempt. First make
the exact 14B model assets available at the existing runtime path, then rerun
the unchanged harness in a separate process. No estimates are substituted for
the requested measurements.
