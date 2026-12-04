# M34C Timing Report

M34C used the successful M34B device-cache path, one model load, 3 warm-ups,
and 10 measured cycles. Correctness passed before and after timing:
hidden/K/V values, logits, finite outputs, and committed device-cache
immutability.

| Metric | Mean ms | Median ms | P95 ms |
|---|---:|---:|---:|
| Full verification, no vocabulary heads | 314.279 | 314.352 | 314.966 |
| Component sum | 314.050 | 314.121 | 314.736 |
| Cache preparation/management | 12.429 | 12.446 | 12.627 |
| Host-to-device transfers | 112.266 | 112.354 | 112.436 |
| NPU execution | 172.741 | 172.747 | 172.900 |
| Device-to-host transfers | 16.615 | 16.560 | 16.980 |
| Vocabulary-head call | 27.725 | 27.776 | 27.897 |

Resident CMM was not changed by timing; cleanup returned to 18 MiB. M34B,
M33, existing runtimes, and compiled artifacts were not modified.
