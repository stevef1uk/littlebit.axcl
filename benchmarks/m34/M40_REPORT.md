# M40 M39 Runtime Optimizations

M40 preserved M39 pending-authoritative-token-first scheduling, validated
draft rollback, model artifacts, prompts, and token limits. Four configurations
were run in one model-loading session:

- Baseline: M39 scheduling with four heads and per-token KV commits
- A: early-stop vocabulary heads
- B: contiguous accepted-prefix K/V commits
- AB: both optimizations

All configurations produced exact token-ID equality against conventional M31
greedy decoding for `add_numbers`, `task_manager`, and `csv_parser`. Rollback
validation also passed.

## Results

Acceptance was identical in every configuration: 120/174 draft tokens
accepted (**68.966%**), with 58 cycles, 177 emitted tokens, and 3.052 emitted
tokens/cycle. The acceptance distribution was 0: 11, 1: 7, 2: 7, 3: 33.
Draft calls were unchanged at 4.017 per cycle mean.

| Configuration | Head calls/cycle mean | Cycle mean ms | KV commit mean ms | Throughput |
|---|---:|---:|---:|---:|
| Baseline | 4.000 | 547.675 | 24.800 | 5.572 tok/s |
| A: early heads | 3.052 | 522.295 | 24.777 | 5.843 tok/s |
| B: contiguous commit | 4.000 | 531.319 | 8.835 | 5.744 tok/s |
| AB: both | 3.052 | 506.038 | 8.841 | **6.031 tok/s** |

Head latency for the baseline was 110.785 ms/cycle; A reduced it to 84.541 ms.
Target cache-management latency fell from 46.460 ms to 30.483 ms with B.
With both optimizations it was 30.418 ms. The AB verification latency was
280.360 ms mean versus 305.427 ms baseline; its P95 cycle latency was
561.004 ms.

Early head execution stopped after the first rejected proposal, or ran all
four heads on full acceptance. Contiguous commit copied each accepted K/V
prefix as one explicitly bounded block per layer and tensor. No algorithmic
acceptance or output behavior changed.

## Residency and artifacts

Combined resident CMM was **4,862 MiB** and cleanup returned it to **18 MiB**.
Saved artifacts are `m40_speculative.py`, `m40_results.json`, `m40_run.log`,
and this report. Previous benchmarks, runtimes, compiled artifacts, and model
files were preserved.
