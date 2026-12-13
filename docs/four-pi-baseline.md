# Four-Pi CPU-only baseline

This is an experimental concurrency baseline, not a production-ready
service or a claim that four Pis accelerate one request.

- Target: Qwen2.5-Coder-7B-Instruct, CPU INT4, with two independent replicas.
- Draft: Qwen2.5-Coder-0.5B-Instruct, CPU speculative decoding.
- Hardware: four Raspberry Pi 5s with 8 GB RAM each; each replica spans two
  Pis with a 14/14 layer split. Both coordinators and drafts run on rpi4-4.
- Network: all four wired adapters reported 2.5 Gb/s Ethernet over 5 Gb/s
  USB throughout the chunk-16 retest.
- Configuration: 512-token context, four threads per target worker, two per
  draft and target prefill chunks of 16 tokens.

The experimental [two-replica server](../server/distributed_replicas_server.py)
defaults to chunk 16. Use `--prefill-chunk 0` for unchunked prefill or supply
another nonnegative chunk size. Chunking requires a coordinator built from
the updated [source](../distributed/coordinator/coordinator_main.cpp); the
native coordinator's own default remains unchunked. Existing accelerator
and paged runtimes are unaffected.

## Chunk-16 retest on four 2.5GbE links

The 2026-12-12 retest used the same two coding prompts, 512-token context,
96-token completion limit, one warmup and ten measured two-request batches.
Prompt lengths were 133 and 142 tokens. All 22 requests, including warmup,
produced 96 tokens and matched the recorded reference text; token-ID parity
was not independently checked.

| Metric | Earlier chunk-16 run | Four-link 2.5GbE retest |
| --- | ---: | ---: |
| Combined output including prefill (tokens/s) | 4.488 | 4.452 |
| Per-request decode (tokens/s) | 3.447 | 3.448 |
| Mean TTFT (s) | 14.150 | 14.278 |
| Mean completion (s) | 41.739 | 41.868 |
| Completion p95 (s) | 43.702 | 43.618 |
| Mean target prefill (s) | 11.760 | 11.845 |
| Mean draft prefill (s) | 2.381 | 2.424 |
| Mean queue wait (ms) | 0.111 | 0.119 |

Completion p95 is nearest-rank over only 20 requests and is indicative.
Combined output includes prefill and any queueing, not synchronized
decode-only throughput. The retest does not demonstrate a throughput
improvement. Only chunk 16 was retested, so the optimal chunk on the
corrected network has not been established.

In the retest, all 40 health samples per Pi reported `throttled=0x0` and
all link samples reported 2.5 Gb/s Ethernet and 5 Gb/s USB. Peak temperatures
were 63.7 C on rpi5d, 63.1 C on rpi58, 68.1 C on rpi4-4 and 70.8 C on
rpi5b. Boot IDs were unchanged, no new kernel errors or network error/drop
counter changes were observed, and temporary processes exited. rpi5b had
six transmit drops before the test and still had six afterward.

Measured-phase host-wide CPU utilization was 40.76%, 50.09%, 57.97% and
48.07% respectively. Average interface RX/TX rates were 3.59/89.17,
92.98/171.91, 5.73/93.86 and 262.46/4.08 KiB/s respectively. These are
host/interface counters, including other activity, not model-only traffic.
Worker synchronization time was not isolated.

The new run log and guarded harness remain local:
`results/cpu7b_25gbe_chunk16_20261212_224558.txt` and
`results/cpu7b_25gbe_rebaseline_20261212.py`.

## Experimental CPU-draft prefill overlap

A separate 2026-12-12 prototype overlapped the CPU draft prefill with
chunk-16 target prefill on one replica: rpi4-4 layers 0:14 and draft, rpi5b
layers 14:28. It used the existing workers, with the CPU draft in a separate
worker and a Python coordinator; it is not the native two-replica service.
Each mode ran twice per 153- and 162-token prompt after two short warmups.
All eight 48-token outputs and both 16-token warmups matched recorded
reference token IDs.

| Prompt tokens | Serial prefill mean (s) | Overlapped prefill mean (s) | Serial / overlap total mean (s) |
| ---: | ---: | ---: | ---: |
| 153 | 15.166 | 14.484 | 26.687 / 26.168 |
| 162 | 16.078 | 15.183 | 28.015 / 27.298 |

Prefill wall time excludes reset; total here is prefill plus decode, not
HTTP latency. These are two samples per prompt and mode, not a sustained
two-replica comparison. Target prefill means rose from 12.747 to 14.484 s
and 13.494 to 15.183 s during overlap; draft means also rose. The measurements
are consistent with contention but do not isolate its cause. Overlapped
target and draft durations must not be added. Keep the existing service
default unchanged pending broader correctness and concurrency tests.

All 22 health samples per host reported `throttled=0x0`; boot IDs stayed
unchanged, no new kernel errors or network error/drop counter changes were
observed, and the experiment processes exited. Peak temperatures were
47.2 C, 49.9 C, 67.5 C and 70.8 C on rpi5d, rpi58, rpi4-4 and rpi5b.
No AXCL session was used. The local raw evidence is
`results/cpu7b_cpu_prefill_overlap_probe_20261212_225925.txt`.

## Two-replica overlap and draft placement research

An isolated Python coordinator compared serial and overlapping draft prefill
with chunk 16, two simultaneous requests, one warmup and ten measured
batches per configuration. The 133- and 142-token prompts each requested 96
tokens. All 88 outputs, including warmups, matched the serial token IDs.
This direct-SSH experiment streams the first token but buffers the remaining
tokens until completion; it is not the native HTTP service.

| Draft placement / prefill | Combined tokens/s including prefill | Decode tokens/s, prompts 1 / 2 | Mean first-token time (s) | Completion p95 (s) |
| --- | ---: | ---: | ---: | ---: |
| Both on rpi4-4, serial | 4.492 | 3.577 / 3.348 | 14.236 | 43.669 |
| Both on rpi4-4, overlap | 4.466 | 3.604 / 3.374 | 13.285 | 43.861 |
| On rpi5d and rpi5b, overlap | 4.830 | 3.771 / 3.500 | 12.770 | 39.978 |
| On rpi4-4, overlap, pinned to separate CPU pairs | 4.423 | 3.549 / 3.342 | 13.354 | 43.973 |

The relocated configuration improved the measured aggregate rate by 7.5%
over this experiment's serial control. Runs were ordered, not randomized;
nearest-rank p95 uses only 20 requests per configuration. These results do
not establish a production HTTP speedup or an optimal placement. The local
drafts and target share CPU cores; pinning each draft to a different pair did
not prevent the target from using those cores. The tests did not measure
DRAM bandwidth, so memory-bandwidth contention remains unresolved. The
chunk-16 service default and production placement are unchanged.

All monitored links reported 2.5 Gb/s Ethernet over 5 Gb/s USB; no new
throttle, boot, kernel-error or network error/drop changes were observed.
Maximum sampled temperatures across the runs were 65.9, 65.3, 68.1 and
73.0 C on rpi5d, rpi58, rpi4-4 and rpi5b, respectively. All experimental
workers exited; no AXCL session was used. Detailed timings, host utilization,
and raw-log links are in the
[validation record](cpu-only-fork/VALIDATION.md#two-replica-cpu-draft-overlap-and-placement).

## Sustained streaming HTTP comparison

The separate experimental Python HTTP coordinator ran serial local drafts
and relocated overlapping drafts for at least ten minutes each. Each batch
had two simultaneous requests; the workload alternated raw and ChatML
versions of two coding tasks, with chunk 16, context 512 and a 96-token
completion limit. This was not the native production coordinator.

| Metric | Serial local drafts | Relocated overlap |
| --- | ---: | ---: |
| Measured duration (s) | 615.202 | 616.884 |
| Measured requests | 28 | 30 |
| Combined generated tok/s, including prefill | 4.369 | 4.669 |
| Combined non-special tok/s | 3.869 | 4.098 |
| Mean decode tok/s per request | 3.495 | 3.685 |
| Mean visible TTFT (s) | 15.646 | 14.062 |
| Completion p95 (s) | 45.022 | 42.493 |

Generated throughput improved by approximately 6.9% in this comparison but
did not reproduce 4.830 tok/s. All recorded token IDs and text matched their
references, and workers and the server exited cleanly. The runs used a fixed
order and only two repeated tasks; p95 is based on 28 or 30 requests. Some
responses were truncated or unhelpful, and generated-token counts include
special tokens. Non-special counts can include whitespace, so neither rate
establishes useful-code throughput or coding quality.

The raw [serial](../results/cpu7b_http_sustained_serial_20261213.txt) and
[relocated](../results/cpu7b_http_sustained_relocated_20261213.txt) logs
contain per-request output, timings and health samples. See the
[validation record](cpu-only-fork/VALIDATION.md#sustained-streaming-http-comparison)
for further limitations.

## Earlier measured chunk sweep

On 2026-12-12, a monitored four-Pi sweep used two repeated coding prompts,
96 output tokens per request, one warmup and ten measured two-request
batches per chunk. Chunks ran in the fixed order 16, 8, 32, 64.
Link speeds during this sweep were not separately recorded. A subsequent
spot check found rpi5d's adapter on USB 2.0 at 480 Mb/s, negotiating 1 Gb/s
Ethernet, despite a 2.5 Gb/s-capable link partner.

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
