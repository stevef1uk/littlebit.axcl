# M35 Persistent-KV Timing Report

M35 preserved the M34C model, prompt, candidates, shape group and correctness
protocol. Group-4 buffers, masks, indices and host output buffers were
persistent; committed prefix K/V was copied device-to-device from resident
group-0 caches. Correctness passed before and after timing, including hidden
states, K/V entries, logits and committed-cache immutability.

| Metric | Mean ms | Median ms | P95 ms |
|---|---:|---:|---:|
| Full verification, no vocabulary heads | 206.503 | 206.483 | 206.703 |
| Component sum | 206.395 | 206.374 | 206.595 |
| Device-to-device KV/cache management | 10.235 | 10.246 | 10.319 |
| Host-to-device transfers (hidden path) | 7.507 | 7.503 | 7.532 |
| NPU execution | 172.514 | 172.528 | 172.699 |
| Device-to-host transfers | 16.139 | 16.127 | 16.213 |
| Vocabulary-head call | 27.733 | 27.760 | 27.907 |

Compared with M34C, host-to-device time fell from 112.266 ms to 7.507 ms and
full verification fell from 314.279 ms to 206.503 ms. Resident CMM was
4511 MiB; cleanup returned to 18 MiB. M34C, M34B, M33, existing runtimes and
compiled artifacts were not modified.
