# M39 Pending-Authoritative-Token-First Speculative Decoding

M39 retained M38 logical draft-KV rollback and changed only scheduling. The
target committed cache excludes the pending authoritative token. Each cycle
decoded that pending token into the draft first, generated three proposals,
and verified `[pending, draft1, draft2, draft3]`. Target predictions from
preceding rows were used to accept proposals. Only the pending token and
accepted proposal rows were committed. Rejections carried the correction
prediction forward as the next pending token without a target correction
decode. Four vocabulary-head calls were retained.

## Correctness

Rollback validation passed for accepted counts 0, 1, and 2, repeated
rejections, and a 139-token prefix exceeding the draft's 128-token prefill
limit. Conventional M31 greedy and M39 generated identical token IDs:

| Prompt | Baseline/speculative tokens | Exact match |
|---|---:|---|
| `add_numbers` | 17 / 17 | yes |
| `task_manager` | 80 / 80 | yes |
| `csv_parser` | 80 / 80 | yes |

## Acceptance, emitted tokens, and draft calls

Across 58 cycles, 174 draft proposals were made and 120 were accepted:

- Acceptance rate: **68.966%**
- Acceptance distribution: 0 accepted: **11**, 1: **7**, 2: **7**, 3: **33**
- Mean emitted tokens/cycle: **3.052**
- Draft calls/cycle: **4.017 mean**, 4.0 median, 5.0 P95

Normal cycles require four draft calls: one pending-token conditioning call
and three proposal calls. A rejection adds one rollback correction call; when
the correction is already resident as the next pending token, the following
cycle avoids the separate conditioning call.

## Latency and throughput

Values are mean / median / P95 milliseconds.

| Component | Mean | Median | P95 |
|---|---:|---:|---:|
| Complete speculative cycle | 554.432 | 555.958 | 611.768 |
| Draft generation and conditioning | 194.430 | 214.901 | 217.943 |
| Target verification plus four heads | 306.510 | 306.497 | 307.379 |
| Target cache management and commit | 47.496 | 53.875 | 55.610 |
| Group setup / indices / masks | 10.693 | 10.688 | 10.852 |
| Device-to-device KV preparation | 11.698 | 11.759 | 12.797 |
| NPU execution | 172.515 | 172.504 | 172.685 |
| Device-to-host final hidden state | 0.265 | 0.262 | 0.279 |
| Vocabulary heads, four calls | 110.847 | 110.830 | 111.164 |
| Accepted KV commit | 25.105 | 32.380 | 32.634 |
| Target correction decode | 0 | 0 | 0 |
| Draft rollback/catch-up | 26.002 | 0 | 63.285 |

Measured decode-only throughput was **5.504 tokens/s**, including draft
conditioning and proposals, target verification, all four heads, cache
management, commits, and draft rollback/catch-up. Initial prompt prefill is
excluded. This improves on M38's 4.045 tokens/s but remains below the 8–10
tokens/s objective.

## Residency and artifacts

Combined resident CMM was **4,862 MiB** and cleanup returned it to **18 MiB**.
Saved artifacts are `m39_speculative.py`, `m39_results.json`,
`m39_run.log`, and this report. Earlier benchmarks, runtimes, compiled
artifacts, and model files were preserved.
