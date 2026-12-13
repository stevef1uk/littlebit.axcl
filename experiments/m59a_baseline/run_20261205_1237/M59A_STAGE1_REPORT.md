# M59A Stage 1 Baseline — 2026-12-05

## Result

The persistent and conventional captures completed successfully in separate
processes. Both commands exited with code 0. No allocation change was made.

The deployed 14B assets were verified against the 50-file manifest before
execution. The runtime used the existing model path, prompt, context length,
42 resident NPU layers, six CPU-tail layers and two native CPU threads.

## Lifecycle memory measurements

Values are measured bytes from `/proc/self/status` and
`/proc/self/smaps_rollup`; CMM is measured AXCL-SMI output.

| Stage | RSS MiB | VmHWM MiB | Private clean MiB | Private dirty MiB | CMM MiB | Position |
|---|---:|---:|---:|---:|---:|---:|
| Before model construction | 325.91 | 325.91 | 78.58 | 238.80 | 18 | — |
| After `PersistentHybrid()` construction | 553.45 | 553.45 | 80.72 | 464.07 | 18 | 0 |
| After `load_npu()` | 517.94 | 703.14 | 46.40 | 463.89 | 6,658 | 0 |
| After prefill | 2,016.84 | 2,016.84 | 1,486.50 | 523.46 | 6,658 | 39 |
| After representative decode | 2,012.34 | 2,016.69 | 1,481.86 | 523.63 | 6,658 | 40 |
| Before maximum-context decode | 2,012.34 | 2,016.69 | 1,481.86 | 523.63 | 6,658 | 0 |
| After maximum-context decode | 2,013.53 | 2,016.69 | 1,482.12 | 524.55 | 6,658 | 1,023 |
| After reset | 2,013.53 | 2,016.69 | 1,482.12 | 524.55 | 6,658 | 0 |
| After cleanup | 2,056.98 | 2,056.98 | 1,482.85 | 567.36 | 18 | — |

The post-cleanup RSS remains high because this is the same process and allocator
state; it is not evidence that model/cache allocations remain live. CMM did
return to the measured 18 MiB idle value.

## K/V accounting

Measured NumPy allocations after construction and through reset:

| Allocation | Shape/dtype from harness | Bytes | MiB |
|---|---|---:|---:|
| Host K | `42 x 1 x 1023 x 1024`, BF16 | 87,994,368 | 83.918 |
| Host V | `42 x 1 x 1023 x 1024`, BF16 | 87,994,368 | 83.918 |
| Host K+V | — | **175,988,736** | **167.836** |
| CPU-tail K caches | six layers, FP32 | 25,141,248 | 23.977 |
| CPU-tail V caches | six layers, FP32 | 25,141,248 | 23.977 |
| CPU-tail K+V | — | **50,282,496** | **47.953** |

These are actual `numpy.ndarray.nbytes` readings, not configuration estimates.
The host K/V total is the proposed allocation target, but this run does not
demonstrate that removing it preserves correctness or reduces peak RSS by the
same amount.

## CMM

| Measurement | CMM |
|---|---:|
| Baseline before construction | 18 MiB |
| Peak observed during model execution | **6,658 MiB** |
| Post-cleanup | 18 MiB |

The 18 MiB post-cleanup value is only an idle-device cleanup measurement. It
does not establish peak CMM savings from removing host K/V arrays; those arrays
are host RAM allocations, while the 6,658 MiB peak is device CMM.

## Correctness

Persistent and conventional comparison arrays had shape `(3, 4, 152064)`.
Across prompt lengths 8, 20 and 39 with three decode steps:

- Maximum absolute logit difference: **0.0**
- Mean absolute logit difference: **0.0**
- Logits: **bit-identical**
- Greedy token IDs: **identical**
- Persistent IDs: `[[17847, 13, 2585], [32964, 429, 4990], [73594, 12669, 198]]`
- Conventional IDs: identical

The persistent reset from maximum context reached position zero and the
subsequent comparison completed. The unchanged harness did not perform a
second identical post-reset generation, so a separate direct reset-
reproducibility assertion is not available in this run.

## Maximum context

Maximum-context decode completed at final position **1023** with no cache-bound
error. The measured interval from the harness timestamps was approximately
**517.76 seconds**. The resulting JSON and NPZ artifacts were written
successfully.

## Timing and preserved artifacts

Persistent stage intervals from the harness timestamps:

- Construction: 2.30 s
- `load_npu()`: 111.86 s
- Prefill: 10.99 s
- Representative decode: 1.56 s
- Maximum-context decode: 517.76 s
- Reset after maximum context: 1.01 s
- Final cleanup: 20.65 s

Raw logs, machine-readable captures and comparison arrays are preserved in this
directory. The original blocked-attempt evidence was not overwritten.

## Decision relevance

The baseline establishes the measured host K/V allocation sizes and the
execution memory envelope. It does **not** justify implementing the proposed
allocation removal yet. A follow-up change would require a separate controlled
run comparing peak RSS, correctness, reset behavior, maximum-context behavior
and cleanup CMM against this baseline.
