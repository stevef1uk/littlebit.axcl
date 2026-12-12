# Four-Pi CPU-only baseline

This is an experimental concurrency baseline, not a production-ready
service or a claim that four Pis accelerate one request.

- Target: Qwen2.5-Coder-7B-Instruct, CPU INT4, with two independent replicas.
- Draft: Qwen2.5-Coder-0.5B-Instruct, CPU speculative decoding.
- Hardware: four Raspberry Pi 5s with 8 GB RAM each; each replica spans two
  Pis with a 14/14 layer split. Both coordinators and drafts run on rpi4-4.
- Network: 2.5GbE-capable wired cluster. In a post-sweep spot check rpi5d's
  adapter enumerated as USB 2.0 at 480 Mb/s and negotiated 1 Gb/s Ethernet,
  even though its link partner advertised 2.5 Gb/s. rpi58, rpi4-4 and rpi5b
  reported 2.5 Gb/s Ethernet. Speeds during the sweep were not separately
  recorded; the rpi5d USB link constrains actual throughput below the
  negotiated Ethernet rate.
- Configuration: 512-token context, four threads per target worker, two per
  draft and target prefill chunks of 16 tokens.

The experimental [two-replica server](../server/distributed_replicas_server.py)
defaults to chunk 16. Use `--prefill-chunk 0` for unchunked prefill or supply
another nonnegative chunk size. Chunking requires a coordinator built from
the updated [source](../distributed/coordinator/coordinator_main.cpp); the
native coordinator's own default remains unchunked. Existing accelerator
and paged runtimes are unaffected.

## Measured chunk sweep

On 2026-12-12, a monitored four-Pi sweep used two repeated coding prompts,
96 output tokens per request, one warmup and ten measured two-request
batches per chunk. Chunks ran in the fixed order 16, 8, 32, 64.

| Chunk | Combined output including prefill (tokens/s) | Per-request decode (tokens/s) | Mean TTFT (s) | Completion p95 (s) | Mean target / draft prefill (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 4.460 | 3.432 | 13.861 | 43.874 | 11.470 / 2.383 |
| 16 | 4.488 | 3.447 | 14.150 | 43.702 | 11.760 / 2.381 |
| 32 | 4.357 | 3.454 | 15.071 | 44.894 | 12.676 / 2.386 |
| 64 | 4.175 | 3.411 | 17.155 | 47.156 | 14.811 / 2.335 |

These are means except completion p95, calculated by nearest rank over only
20 requests per chunk. Combined output includes prefill and any queueing; it
is not synchronized decode-only throughput. All 88 requests, including
warmups, produced 96 tokens and matched recorded reference text; token-ID
parity was not independently checked. The fixed order and repeated prompts
do not establish a meaningful difference between chunks 8 and 16. Worker
synchronization time was not isolated.

All 171 health samples per host reported `throttled=0x0`, boot IDs were
unchanged and the temporary test processes exited. The observed peak
temperatures were 66.4 C, 64.8 C, 68.6 C and 71.4 C on rpi5d, rpi58,
rpi4-4 and rpi5b, respectively. Raw experiment logs remain local.

This does not establish long-term reliability or automatic worker recovery.
The current service does not proactively detect every worker loss, and it
does not restart failed workers.

Independently authored code is Apache-2.0; upstream Samsung LittleBit is
CC BY-NC 4.0, and Qwen is Apache-2.0. Vendor model redistribution terms
remain unresolved; no model weights or proprietary SDK components are
included in this baseline.
