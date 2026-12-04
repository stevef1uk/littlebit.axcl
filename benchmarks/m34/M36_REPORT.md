# M36 Device-Resident Hidden-State Chaining Report

M36 reused the validated M35 model, prompt, four candidate IDs, shape group 4,
and device-resident KV handling. It chained each layer's hidden output directly
to the next layer's input and retained only the final hidden-state transfer
needed for vocabulary-head execution. The run used one model load, 3 warm-ups,
and 10 measured cycles.

## Correctness

Correctness passed both before and after timing:

- All 28 layer hidden states: exact
- All K/V outputs: exact
- Vocabulary logits at all four positions: exact
- Outputs finite: yes
- Committed device KV cache modified: no

The candidate IDs were `[73594, 12669, 198, 750]`. Diagnostic readbacks and
correctness comparisons were outside timed sections.

## Timing

All values are milliseconds; verification excludes vocabulary-head calls.

| Component | Mean | Median | P95 |
|---|---:|---:|---:|
| Full four-position verification | 193.907 | 194.202 | 194.523 |
| Device-to-device KV/cache management | 10.472 | 10.575 | 10.617 |
| Host-to-device hidden input | 0.288 | 0.289 | 0.292 |
| NPU execution | 172.619 | 172.653 | 172.901 |
| Device-to-host outputs | 10.414 | 10.578 | 10.627 |
| Vocabulary head, four calls | 27.740 | 27.754 | 27.868 |

The summed component timings were 193.793 ms mean, versus 193.907 ms measured
wall-clock verification. Adding four vocabulary-head calls gives approximately
221.647 ms mean per full verification cycle before candidate acceptance
processing.

M36 reduced the M35 host-to-device component from 7.507 ms to 0.288 ms mean
by eliminating intermediate hidden-state transfers. Full verification changed
from 206.503 ms to 193.907 ms mean; NPU execution remains the dominant cost.

## Residency and limitations

Resident CMM was 4,511 MiB; cleanup returned CMM to 18 MiB. The run began with
18 MiB CMM, 6,949.8 MiB available RAM, and no active throttling increase was
reported. This benchmark validates the compiled AXModel verification path and
its device-cache behavior, not end-to-end speculative decoding or sustained
single-token generation throughput. M33 projections were not modified.

Saved measurements: `m36_timing_results.json` and `m36_timing_cleanup.json`.
