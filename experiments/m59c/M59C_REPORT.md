# M59C Persistent-only Host K/V Allocation Removal

## Result

**PASS.** The authorized persistent-only change completed static checks and
runtime validation. Conventional behavior remained unchanged. No M59A or M59B
evidence was modified, and no model compilation or download was performed.

## Exact implementation diff

Preserved in `m59c_runtime.diff`. The two modified source files are:

- `runtime/qwen14b_hybrid_cpu.py`
  - Added `allocate_host_kv=True` to `HybridLLM.__init__`.
  - Preserved default allocation and conventional behavior.
  - Set `self.k` and `self.v` to `None` only when disabled.
- `runtime/qwen14b_hybrid_persistent_kv.py`
  - Added `PersistentHybrid.__init__` with `allocate_host_kv=False`.
  - Reset now clears CPU-tail caches and position without calling base host-K/V
    clearing.
  - Persistent decode passes `None` placeholders; `PersistentKVSession.decode`
    already skips host K/V values and performs device-resident K/V updates.

## Checks and exit codes

| Check | Exit/result |
|---|---:|
| `git diff --check` | 0 |
| Local AST parse of both modified files | 0 |
| Remote AST parse after deployment | 0 |
| Persistent lifecycle capture | 0 |
| Conventional comparison capture | 0 |
| Repeated reset reproducibility capture | 0 |

## Host K/V allocation

The modified persistent capture reported `present: false`, `nbytes: 0` for
both host K and host V at every allocation snapshot. The focused reset test
also reported:

```json
{"host_k": {"present": false, "nbytes": 0},
 "host_v": {"present": false, "nbytes": 0}}
```

The CPU-tail caches remained present and unchanged:

- K: 25,141,248 bytes
- V: 25,141,248 bytes
- Combined: 50,282,496 bytes / 47.953 MiB

## Persistent memory comparison

Values are measured from `/proc/self/status` and `smaps_rollup`. M59A is the
unchanged reference run.

| Stage | M59A RSS MiB | M59C RSS MiB | Difference MiB | M59A VmHWM MiB | M59C VmHWM MiB |
|---|---:|---:|---:|---:|---:|
| Before construction | 325.906 | 323.000 | -2.906 | 325.906 | 323.000 |
| After construction | 553.453 | 465.781 | **-87.672** | 553.453 | 465.781 |
| After NPU load | 517.938 | 437.063 | **-80.875** | 703.188 | 616.359 |
| After prefill | 2,016.844 | 1,876.531 | **-140.313** | 2,016.844 | 1,876.531 |
| After representative decode | 2,012.344 | 1,886.375 | **-125.969** | 2,016.688 | 1,886.375 |
| Before maximum-context decode | 2,012.344 | 1,874.000 | **-138.344** | 2,016.688 | 1,885.484 |
| After maximum-context decode | 2,013.531 | 1,880.578 | **-132.953** | 2,016.688 | 1,885.484 |
| After reset | 2,013.531 | 1,880.578 | **-132.953** | 2,016.688 | 1,885.484 |
| After cleanup | 2,056.984 | 1,913.172 | **-143.813** | 2,056.984 | 1,913.172 |

The observed RSS reduction is smaller than the 167.836 MiB NumPy allocation
because allocator, temporary activation, memory-map and runtime effects vary
between processes. The host arrays themselves were genuinely absent.

## CMM

| Measurement | M59A | M59C |
|---|---:|---:|
| Baseline | 18 MiB | 18 MiB |
| Peak execution | 6,658 MiB | 6,658 MiB |
| Post-cleanup | 18 MiB | 18 MiB |

The change did not alter device-resident K/V buffers or CMM usage.

## Correctness

M59C persistent versus M59C conventional comparison:

- Logit shape: `(3, 4, 152064)`
- Maximum absolute logit difference: **0.0**
- Mean absolute logit difference: **0.0**
- Logits bit-identical: **yes**
- Greedy token IDs identical: **yes**
- M59C conventional versus M59A conventional: bit-identical logits and token
  IDs
- M59C persistent versus M59A conventional: bit-identical logits and token IDs

The repeated reset test generated the same token sequence twice:

```text
[73594, 12669, 198, 750, 912, 32964, 2877, 11, 293, 982,
 262, 470, 264, 488, 293, 198, 73594, 151645]
```

Both runs ended at position 56 and `identical` was `true`.

## Context and cache behavior

- Maximum-context decode completed at position **1023**.
- No cache-bound error occurred.
- CPU-tail K/V dimensions and nbytes remained unchanged.
- Reset preserved position semantics and CPU-tail cache reset behavior.
- Device CMM returned to 18 MiB after cleanup.

## Artifacts

Run artifacts are under:
`experiments/m59c/run_20261205_1311/`

They include persistent and conventional JSON captures, raw logs, comparison
NPZ files and `reset_repro.json`. The exact source diff is
`experiments/m59c/m59c_runtime.diff`; this report and
`M59C_summary.json` provide the structured result.
