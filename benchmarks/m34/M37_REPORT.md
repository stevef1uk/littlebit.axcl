# M37 End-to-End Greedy Speculative Decoding

M37 ran three draft proposals per cycle using the resident M32 0.5B draft
model and M31 7B target model. The target remained authoritative. Each target
verification used width 4: three draft proposals followed by the current
authoritative target token. Accepted target KV slots were committed with
device-to-device copies; rejected suffixes were discarded, correction tokens
were decoded through the target path, and the draft cache was replayed from
the committed token sequence after rejection.

## Correctness

Conventional M31 greedy decoding and M37 produced identical token IDs for all
three M33 prompts:

| Prompt | Baseline/speculative tokens | Exact match |
|---|---:|---|
| `add_numbers` | 17 / 17 | yes |
| `task_manager` | 80 / 80 | yes |
| `csv_parser` | 80 / 80 | yes |

No correctness failure occurred. The M36 vocabulary-head result of 27.740 ms
was **per call**, not for four calls. M37 measured four calls at approximately
111.067 ms per verification cycle.

## Acceptance and throughput

Across 72 cycles, 216 draft tokens were proposed and 149 were accepted:

- Acceptance rate: **68.981%**
- Mean emitted tokens/cycle: **2.458**
- Acceptance distribution: 0 accepted: **15**, 1: **7**, 2: **8**, 3: **42**
- Measured decode throughput: **1.863 tokens/s**

Throughput includes draft generation, target verification, all four vocabulary
heads, cache preparation and commits, target correction decoding, and draft
resynchronisation. Initial prompt prefill is excluded from this decode-only
throughput figure.

## Latency

Values are milliseconds; mean / median / P95:

| Component | Mean | Median | P95 |
|---|---:|---:|---:|
| Complete speculative cycle | 1319.651 | 499.399 | 4840.017 |
| Draft generation (3 tokens) | 164.619 | 164.270 | 167.668 |
| Target verification plus four heads | 307.301 | 307.050 | 310.384 |
| Target cache management and commit | 40.087 | 46.969 | 48.372 |
| Group setup / indices / masks | 11.433 | 11.426 | 11.529 |
| Device-to-device KV preparation | 11.398 | 11.430 | 12.457 |
| NPU execution | 172.305 | 172.333 | 172.473 |
| Device-to-host final hidden state | 0.286 | 0.285 | 0.304 |
| Vocabulary heads, four calls | 111.067 | 111.041 | 111.597 |
| Accepted KV commit | 17.256 | 24.373 | 25.190 |
| Target correction decode | 94.351 | 0.000 | 234.674 |
| Draft resynchronisation | 733.539 | 0.000 | 4117.511 |

Large mean/P95 cycle latency is caused by rejection-triggered draft replay.
M37 is functionally correct but does not meet the 8–10 token/s objective.

## Residency and artifacts

Combined resident CMM was **4,862 MiB** and cleanup returned it to **18 MiB**.
The benchmark saved `m37_results.json` and `m37_run.log`. The implementation
is `m37_speculative.py`. Previous benchmarks, runtimes, compiled artifacts
and model files were preserved.
