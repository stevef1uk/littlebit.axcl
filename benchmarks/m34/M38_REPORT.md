# M38 Draft-KV Rollback Speculative Decoding

M38 replaced M37's rejection-triggered full-prefix draft replay with logical
device-cache rollback. After each rejection, rejected K/V slots are cleared,
the draft position is reset to the committed prefix plus accepted proposals,
and only the authoritative target correction token is decoded. M37's
candidate ordering, target correction path, four vocabulary-head calls, three
prompts, and 80-token limit were unchanged.

## Validation and correctness

Rollback matched full replay exactly for accepted counts 0, 1, and 2, at a
139-token committed prefix (over the 128-token draft prefill limit). Repeated
rejections also matched exactly. All rollback validation passed.

Conventional M31 greedy and M38 generated identical token IDs:

| Prompt | Baseline/speculative tokens | Exact match |
|---|---:|---|
| `add_numbers` | 17 / 17 | yes |
| `task_manager` | 80 / 80 | yes |
| `csv_parser` | 80 / 80 | yes |

Acceptance was unchanged from M37: 149/216 draft tokens, **68.981%**. The
distribution was 0 accepted: 15 cycles, 1: 7, 2: 8, 3: 42.

## Throughput and latency

Values are mean / median / P95 milliseconds.

| Component | Mean | Median | P95 |
|---|---:|---:|---:|
| Complete speculative cycle | 607.787 | 496.451 | 784.267 |
| Draft generation (3 tokens) | 161.986 | 161.964 | 162.805 |
| Target verification plus four heads | 306.521 | 306.471 | 307.675 |
| Target cache management and commit | 39.413 | 45.946 | 47.621 |
| Group setup / indices / masks | 10.778 | 10.789 | 10.878 |
| Device-to-device KV preparation | 11.563 | 11.632 | 12.587 |
| NPU execution | 172.413 | 172.415 | 172.640 |
| Device-to-host final hidden state | 0.259 | 0.258 | 0.270 |
| Vocabulary heads, four calls | 111.102 | 111.156 | 111.495 |
| Accepted KV commit | 17.071 | 24.375 | 24.608 |
| Target correction decode | 94.095 | 0.000 | 233.903 |
| Draft KV rollback plus correction | 25.503 | 0.000 | 63.406 |

M38 emitted 2.458 tokens/cycle on average and achieved **4.045 tokens/s**
decode-only throughput, including draft generation, verification, vocabulary
heads, cache operations, corrections, and rollback. Initial prompt prefill is
excluded. This is a 2.17x improvement over M37's 1.863 tokens/s, but remains
below the 8–10 tokens/s objective.

## Residency and artifacts

Combined resident CMM was **4,862 MiB** and cleanup returned it to **18 MiB**.
Saved artifacts are `m38_speculative.py`, `m38_results.json`,
`m38_run.log`, and this report. Prior benchmarks, runtimes, compiled
artifacts, and model files were preserved.
