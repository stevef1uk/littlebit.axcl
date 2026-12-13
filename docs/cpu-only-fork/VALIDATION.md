# CPU-only fork validation and evidence plan

**Status:** Bounded 7B network tests and measurements are recorded in section 5.
The remaining items are validation requirements, not claims that they passed.

## 1. Build isolation

Proposed CPU-only build commands, to run only when a build is authorized:

```sh
cmake -S . -B build-cpu-only -DLITTLEBIT_BUILD_AXCL=OFF
cmake --build build-cpu-only --parallel 2
ctest --test-dir build-cpu-only --output-on-failure
```

Check the resulting CPU executables with `ldd` (or the platform equivalent); none may
link `libaxcl` or another vendor runtime. Keep builds in a new directory so existing
builds and benchmark artifacts are not overwritten. Confirm that CPU inference does not
allocate NPU CMM.

## 2. Correctness gates

### Existing 0.5B CPU path

- Run existing unit tests for quantization, scalar/NEON kernels and transformer/backend
  behavior. Add focused model-loading, cache-reset and rollback tests before depending
  on those behaviors in the distributed runtime.
- Run [test_distributed.py](../../tests/integration/test_distributed.py) against the
  same 0.5B model with one-node reference and three local pipeline stages.
- Verify invalid token IDs, invalid generation lengths, clean `QUIT` and worker
  shutdown handling.

This is a CPU runtime baseline only; it is not evidence that the 7B target path works.

### Distributed 7B greedy path

- Validate every manifest field and shard file size before loading.
- Check contiguous, non-overlapping layer ownership, embeddings only on the first stage
  and final norm/head only on the last.
- For fixed prompts, compare the token IDs and per-position outputs against a
  single-process CPU reference using the identical quantized target bundle.
- Repeat after reset and at context boundaries; verify no hidden-state or KV position
  drift between workers.
- Inject controlled protocol errors and disconnects in tests; the coordinator must
  report failure and cleanly reset or terminate the request.

The integration runner accepts `--model-config` and contiguous `--splits` options.
For a local two-stage 7B check, pass:

```text
--model-config qwen2_5_coder_7b --splits 0:14,14:28
```

A same-host pass validates the worker pipeline and greedy parity only; it does
not replace the intended `rpi5d`/`rpi58` network test.

### Speculative path

- Compare the full emitted token sequence with target-only greedy decoding.
- Exercise accepted proposal lengths from zero through the full width, mismatch at each
  row, EOS in each row, empty/invalid proposal input, and context exhaustion.
- Check target and draft KV positions after commit and rollback on every worker.
- Verify vocabulary/tokenizer IDs explicitly; never rely only on matching tensor sizes.
- Repeat each correctness case after a complete request reset.

## 3. Performance measurement

Use the same pinned model artifacts, tokenizer, prompts, output limits, context,
thread counts and warmup policy for target-only and speculative comparisons. Record:

- prompt and completion token counts;
- prefill and decode wall time and tokens/second;
- draft proposal time and target verification time;
- accepted/proposed draft counts and emitted tokens per cycle;
- bytes and time spent transferring activations;
- per-node peak and idle RSS, CPU utilization, temperature and throttling state;
- exact source revision, compiler, build flags, runtime configuration and model hashes.

Report p50/p95 for repeated runs where practical. Label projections as estimates; do not
compare AXCL M63 measurements with CPU-only runs as if they were matched results. Do
not claim a multi-Pi speedup based only on isolated worker timings.

## 4. Operational checks

- Use host-run binaries only; do not start Ollama, k3s, AXCL or NPU workers.
- Start target stages before the coordinator and confirm each reports the expected
  model hash, layer range and context.
- Stop the coordinator and workers explicitly after each run; confirm all test
  processes exit and per-node memory returns to its pre-test baseline.
- Stop testing immediately on power, thermal, memory or I/O errors.
- Keep logs and measurements in a new, uniquely named result file. Do not overwrite
  prior benchmark evidence or commit model weights.

## 5. Evidence status

Existing reports establish earlier CPU milestones at 0.5B: the draft parity/build
report records 6/6 tests, and the 3-/4-Pi distributed reports record exact token
matches against single-node CPU generation. Those reports do not establish the
7B CPU path or the corrected `rpi8c` coordinator plus `rpi5d`/`rpi58` target
topology. The 3-Pi5 report measured lower single-request throughput than the
single-node baseline.

The root `to-do.md` contains an older launch plan. Read-only preflight found its
M63 target directories absent on the target Pis, the named worker binary absent
on `rpi8c`, and the then-current coordinator CLI incompatible with `--max-pos`.
Do not run those historical commands. A full CPU-format 7B bundle now exists on
`rpi5d`, and the tail shard was copied and verified on `rpi58`. The owner
approved its native build, which passed 6/6 CTest cases.

On the intended three-host topology, greedy and speculative modes each matched
a fresh single-node 7B CPU reference for five short requests with context 16:
including repeated requests, partial acceptance, rejection, fallback and a
context-boundary case. The results are
[greedy](../../results/phase3_7b_network_greedy_20261211_1450.txt) and
[speculative](../../results/phase4_7b_network_speculative_20261211_1455.txt).

Three further requests with a 24-token output limit and context 64 matched
their reference in
[greedy, configured for two target threads](../../results/phase5_7b_network_long_greedy_t2_20261211.txt),
[speculative, configured for two target threads](../../results/phase5_7b_network_long_speculative_t2_20261211.txt),
and [greedy, configured for three target threads](../../results/phase5_7b_network_long_greedy_t3_20261211.txt).
The original NEON kernel did not explicitly set the OpenMP thread count, and
`OMP_NUM_THREADS` was unset on both target hosts. These runs do not establish
an actual two-versus-three-thread comparison.
These are two prompts, one repeated, not three independent prompts. The exact
[experiment harness](../../results/cpu7b_network_probe_20261211.py) records
host addresses and artifact paths; verify those before reuse and write results
to a new file.

For these three sequential requests, greedy decode rates with the two-thread
setting were
2.244, 2.267 and 2.262 tokens/s; speculative rates were 2.533, 2.060 and
2.534 tokens/s. Total request times were respectively 12.341, 11.716 and
12.244 seconds for greedy, versus 11.251, 12.843 and 11.291 seconds for
speculation. The draft accepted 40 of 84 proposed tokens, including the
repeated prompt. Three-thread greedy rates were 2.260, 2.262 and 2.244
tokens/s. These are bounded cross-run comparisons, not a general speedup or
sustained performance claim. The slower short speculative samples illustrate
that acceptance and prompt length matter. Later prototype results are below.

Sampled temperatures peaked at 64.8 C on `rpi5d`, 59.3 C on `rpi58` and
52.1 C on `rpi8c` across the longer runs; no current throttle flags were
reported. `rpi8c` reported historical flags `0x50000`. Both workers exited
normally for each run, no test process remained, and the rpi8c AXCL status
reported 18/7040 MiB CMM and an empty process table. Its status utility also
reported a nonfatal log-file permission warning.

These passes do not prove all rejection positions, full acceptance, EOS,
disconnect recovery, long-context behavior or model quality; the comprehensive
speculative gate above remains open. Network transfer, per-cycle timings and
peak RSS were not separately measured.

### CPU profiling investigation

The existing binaries were profiled with GDB function-entry/return breakpoints,
not rebuilt. One greedy request produced eight tokens identical to the CPU
reference. Across seven decode steps, mean measured wall times were 191.6 ms
for the first 14 target layers, 211.3 ms for the last 14, and 32.5 ms for
the output head. Coordinator decode averaged 449.1 ms/step. The approximately
13.7 ms/step difference includes transport, orchestration, serialization and
debugger effects; it is **not** a measurement of network latency alone.
See the [request log](../../results/phase6_cpu7b_gdb_greedy_20261211_1500.txt)
and raw [first-stage](../../results/phase6_cpu7b_gdb_greedy_rpi5d_20261211_1500.txt)
and [second-stage](../../results/phase6_cpu7b_gdb_greedy_rpi58_20261211_1500.txt)
samples. Results are short, debugger-instrumented samples, not sustained rates.

One instrumented speculative request emitted 24 reference-identical tokens.
Eight four-token verification batches averaged 380.7 ms for the first stage,
408.0 ms for the second and 62.9 ms for the head. One three-token batch took
568.6, 605.8 and 47.6 ms respectively. The three-token sample has a different
position and occurs only once, so this is not a controlled benchmark; source
inspection nevertheless confirms that shard remainders of two or three tokens
are processed as individual layer passes rather than a partial batch.
See the [request log](../../results/phase6_cpu7b_gdb_speculative_20261211_1501.txt)
and raw [first-stage](../../results/phase6_cpu7b_gdb_speculative_rpi5d_20261211_1501.txt)
and [second-stage](../../results/phase6_cpu7b_gdb_speculative_rpi58_20261211_1501.txt)
samples.

The earlier [M60 report](../../benchmarks/m60/M60_REPORT.md) already documents
an independently measured CPU batch-four kernel that unpacks each weight block
once for four rows. Its 14B six-layer/head results and exactness checks do not
establish a gain or exactness in this 7B distributed implementation. Its
[kernel](../../benchmarks/m60/bench_tail_batch4.cpp) is relevant prior art for
an isolated comparison; partial-batch handling and batch-specific thread counts
also merit measurement. Long-context attention work should consider the earlier
[M60B findings](../../benchmarks/m60/M60B_REPORT.md). Workspace reuse alone
did not show a repeatable gain in the separate
[14B workspace experiment](../../CONVENTIONAL_14B_CPU_OPTIMIZATION_REPORT.md).
The [M62 head](../../benchmarks/m62/m62_worker.cpp) also uses early-stopping
verification in groups, avoiding later head rows after rejection. It requires
protocol/verification changes for this distributed backend and the measured
benefit for this 7B pipeline is unknown.

The original target workers exchanged activations over `eth1` on
`192.168.10.x`, while `rpi8c` used Wi-Fi for control. In a separate
[wired-control experiment](../../results/phase6_cpu7b_wired_control_20261211_1502.txt),
the coordinator ran on `rpi5d` and used local and wired control connections.
The same three 24-token requests matched their references at 2.309-2.320
tokens/s, versus 2.244-2.267 in the previous Wi-Fi-control run. Coordinator
placement also changed, and these are short cross-run samples, so the difference
cannot be attributed solely to Wi-Fi or extrapolated to speculative mode.

### Experimental CPU batch prototype

The default-off `LITTLEBIT_EXPERIMENTAL_BATCH` build option selects isolated
[NEON](../../backends/arm_cpu/neon_matmul_batch_proto_20261211.cpp) and
[shard](../../backends/arm_cpu/shard_batch_proto_20261211.cpp) implementations.
The NEON path reuses unpacked INT4 weights for batches of two through four;
partial shard batches no longer run as separate layer passes. Batch-one and
larger-than-four matmuls retain the original algorithm. The prototype requests
the configured OpenMP thread count. Existing default builds and paged runtimes
are unchanged.

The [batch test](../../tests/unit/test_batch_prototype_20261211.cpp) checks
exact scalar parity for batch sizes 1-5, input widths 32, 96 and 512 and
requested thread counts 1, 2 and 4. The experimental build passed 9/9 CTest
cases on OMEN and 7/7 each on
[rpi8c](../../results/phase7_cpu7b_batch_build_rpi8c_20261211_1507.txt) and
[rpi58](../../results/phase7_cpu7b_batch_build_rpi58_20261211_1507.txt).
The rpi8c-built worker was copied to rpi5d and its hash verified. Prototype
[greedy](../../results/phase7_cpu7b_proto_boundary_greedy_t2_20261211.txt)
and [speculative](../../results/phase7_cpu7b_proto_boundary_spec_t2_20261211.txt)
runs each matched five short reference requests, including a context-16
boundary.

The following matched sequential runs use the same three 24-token requests
at context 64, two distinct prompts with the first repeated. The original
coordinator and draft run on rpi8c, with `OMP_NUM_THREADS=2`; target workers
run on rpi5d and rpi58, with `OMP_NUM_THREADS` explicitly set to the shown
target count for both variants. Each run compared its complete output against
a fresh single-node reference. Paired variants produced identical tokens and
identical proposal and acceptance counts.

| Mode / target threads | Variant | Decode tokens/s, in request order | Total seconds, in request order |
| --- | --- | --- | --- |
| Speculative / 2 | [baseline](../../results/phase7_cpu7b_batch_baseline_spec_t2_20261211.txt) | 1.583, 1.293, 1.594 | 17.326, 20.846, 17.105 |
| Speculative / 2 | [prototype](../../results/phase7_cpu7b_batch_proto_spec_t2_20261211.txt) | 2.329, 1.876, 2.314 | 11.850, 14.380, 11.847 |
| Speculative / 4 | [baseline](../../results/phase7_cpu7b_batch_baseline_spec_t4_20261211.txt) | 2.498, 2.081, 2.483 | 11.617, 12.820, 11.451 |
| Speculative / 4 | [prototype](../../results/phase7_cpu7b_batch_proto_spec_t4_20261211.txt) | 3.585, 2.922, 3.558 | 7.717, 9.256, 7.698 |
| Greedy / 4 | [baseline](../../results/phase7_cpu7b_batch_baseline_greedy_t4_20261211.txt) | 2.223, 2.246, 2.247 | 12.394, 11.836, 12.338 |
| Greedy / 4 | [prototype](../../results/phase7_cpu7b_batch_proto_greedy_t4_20261211.txt) | 2.200, 2.257, 2.239 | 11.592, 11.343, 11.318 |

The speculative decode increase in these paired samples was 45.1-47.1% at
two threads and 40.4-43.5% at four. Greedy decode was approximately unchanged,
while prototype prompt processing was faster in these samples. The repeated
prompt accepted 14 of 26 draft tokens each time; the other accepted 12 of 32.
The original implementation does not constrain its OpenMP team to the CLI
setting, so the explicit environment is important; these results do not isolate
the two prototype changes individually. They are short, sequential cross-run
samples, not a sustained throughput or general workload guarantee. The
[harness](../../results/cpu7b_batch_compare_20261211.py) records the exact
configuration and host health.

Workers and coordinator exited, and rpi8c reported 18/7040 MiB CMM with an
empty process table after testing; its status utility reported a nonfatal
log-file permission warning. The prototype remains default-off: broader prompt
and long-context performance, each rejection position, full acceptance, EOS,
disconnect recovery and model quality still require validation. Further
compiler jobs require approval.

### Initial one-versus-two target scaling check

The [scaling run](../../results/cpu7b_scaling_1_2_greedy_20261211_2206.txt)
used the same 7B block32 INT4 bundle, three greedy 24-token requests at
context 64, four configured target threads and the same prompt order: two
different short prompts, with the first repeated. The one-target reference
ran on rpi5d; the two-target run split layers 0:14 and 14:28 across rpi5d
and rpi58, with the coordinator on rpi8c. No draft was used.

| Target Pis | Decode tokens/s, request order | Prefill seconds, request order |
| --- | --- | --- |
| 1 | 2.315, 2.339, 2.357 | 6.202, 1.620, 1.945 |
| 2 | 2.237, 2.262, 2.258 | 3.428, 1.271, 1.047 |

All three full output sequences matched. Mean decode was 2.337 versus
2.252 tokens/s, approximately 3.6% lower with two targets in this sample.
The first request includes cold effects; no explicit warmup or randomization
was used. The single-node reference uses the original CPU executable, while
the two-target run uses the experimental batch-prototype workers. Thus this
is preliminary, not a fully controlled or sustained scaling curve, and the
prefill measurements are not a clean warm comparison. It does not measure
three or four target Pis or establish coding quality.

The workers exited cleanly; sampled temperatures stayed below 60 C, no
current throttle bits were reported, and rpi8c returned to 18/7040 MiB CMM
with an empty AXCL process table. Historical rpi8c flags were `0x50000`.
After the owner approved copying the model to rpi8c, the entire 7B CPU
bundle was copied into the new
`models/cpu_qwen7b_full_cpu_20261211_2208` directory on that Pi. The
[transfer record](../../results/cpu7b_rpi8c_full_copy_20261211_2208.txt)
reports 340 matching per-file SHA-256 checksums, 4 MiB/s rate limiting and
1,389.7 seconds transfer time. No current throttle bits or monitored kernel
errors were reported; rpi8c subsequently reported 18/7040 MiB CMM and an
empty AXCL process table. This verifies the copy, not model execution.

### Three- and four-target scaling checks

After the owner requested the remaining tests, layers 7:19 were copied to a
new directory on wired rpi5b. All 144 file checksums matched; the
[transfer record](../../results/cpu7b_rpi5b_shards_copy_20261211_2234.txt)
records the health checks. The rpi58 batch-prototype worker was also copied to
rpi5b with a matching SHA-256. The rpi5d and rpi8c workers share the same
prototype binary; rpi58 and rpi5b use the same separately built binary.

The [three-target](../../results/cpu7b_scaling_3_greedy_20261211_2234.txt)
and [four-target](../../results/cpu7b_scaling_4_greedy_20261211_2234.txt)
tests used the same prompts, limits and settings as the one-/two-target
check above. They compared each complete output with its recorded single-Pi
reference; all six outputs matched. No draft was used.

| Target Pis | Decode tokens/s, request order | Mean tokens/s | Prefill seconds, request order |
| --- | --- | ---: | --- |
| 1 | 2.315, 2.339, 2.357 | 2.337 | 6.202, 1.620, 1.945 |
| 2 | 2.237, 2.262, 2.258 | 2.252 | 3.428, 1.271, 1.047 |
| 3 | 2.204, 2.197, 2.189 | 2.197 | 1.245, 1.136, 1.077 |
| 4 | 2.208, 2.220, 2.208 | 2.212 | 2.510, 1.199, 1.082 |

The three-target split was 9/10/9 layers on rpi5d/rpi5b/rpi58, using
wired data links. The four-target split was 7/7/7/7 on
rpi5d/rpi5b/rpi58/rpi8c; its last activation link used Wi-Fi, and rpi8c
hosted both the head and coordinator. Coordinator control connections used
Wi-Fi. The one-target run used a different executable from the multi-target
workers; the runs were sequential, with no explicit warmup or randomization.
These are only two short prompts, one repeated, so neither the small
three-versus-four difference nor prefill differences establish a repeatable
speedup. This serial layer pipeline did not accelerate single-request greedy
decode in these samples. It does not rule out throughput gains from overlapping
concurrent requests, speculative decoding or different distributions, nor does
it measure 32B performance, paging-free residency or coding quality.

All workers exited successfully; sampled temperatures did not exceed 58.2 C,
no current throttling or monitored kernel errors were reported, and rpi8c
returned to 18/7040 MiB CMM with an empty AXCL process table. Historical rpi8c
throttle flags remained `0x50000`. The isolated
[test harness](../../results/cpu7b_scaling_3_4_20261211_2234.py) records
the exact setup.

### Two concurrent independent requests

The current worker owns one `CpuShard` and KV cache, while the coordinator
processes `GEN` commands serially. Interleaving independent requests within
one worker would therefore require separate per-request cache state and
scheduling. Instead, this isolated test ran two complete, separate worker
pipelines on the same three wired Pis. Each replica had its own coordinator,
workers and KV caches; the replicas map the same read-only weight files.
This tests concurrent replicas, not a shared-worker multi-request scheduler.

Each pipeline used the 9/10/9 layer split, context 64, two distinct short
token prompts of seven and eight tokens, and a 24-token completion limit.
Each replica was warmed once. Two measured pairs used the prompts in opposite
orders; the concurrent run was repeated with freshly started replicas.
All outputs matched the earlier single-Pi CPU reference.

| Mode | Threads per worker | Pair wall seconds | Aggregate output tokens/s, including prefill |
| --- | ---: | --- | --- |
| [Serial](../../results/cpu7b_concurrent_serial4_20261211_2254.txt) | 4 | 23.031, 23.083 | 2.084, 2.079 |
| [Serial](../../results/cpu7b_concurrent_serial2_20261211_2254.txt) | 2 | 22.583, 22.489 | 2.125, 2.134 |
| [Concurrent](../../results/cpu7b_concurrent_parallel2_20261211_2254.txt) | 2 per replica | 15.694, 11.442 | 3.058, 4.195 |
| [Concurrent repeat](../../results/cpu7b_concurrent_parallel2_repeat_20261211_2254.txt) | 2 per replica | 12.555, 12.692 | 3.823, 3.782 |

Each aggregate rate is 48 emitted tokens divided by the wall time from the
first submission to the last completion, including both prefills. Concurrent
request intervals overlapped by 11.206–15.144 seconds. Per-request latency
was 11.206–15.694 seconds concurrently versus 11.450–11.590 seconds in the
four-thread serial runs; serial per-request latency excludes time waiting
behind the other request. Time to first token was 1.888–2.334 seconds
concurrently versus 1.055–1.173 seconds serially with four threads.

These bounded results show higher combined throughput in these samples, but
not the source of the gain: replica scheduling, thread count and contention
also differ. They do not prove a shared-pipeline scheduling speedup, sustained
throughput, quality, paging-free residency or performance on longer prompts.
The [harness](../../results/cpu7b_concurrent_replicas_20261211_2254.py)
records timing boundaries and parity checks. All workers exited; sampled
temperatures peaked at 60.4 C, current throttle bits stayed clear, and no
monitored kernel errors were reported. rpi8c returned to 18/7040 MiB CMM with
an empty AXCL process table; its historical throttle flags were `0x50000`.

### Two-replica service power hold

The experimental [replica service](../../server/distributed_replicas_server.py)
uses a bounded least-loaded queue over two independent 14/14 CPU target
pipelines, rpi5d/rpi58 and rpi8c/rpi5b. Both coordinators and CPU 0.5B
drafts run on rpi8c; the second pipeline uses Wi-Fi. The missing rpi5b tail
files were copied over Ethernet and verified; the complete assembled tail
hash matched rpi58. Focused HTTP and queue tests passed 4/4 before the
physical run.

The [physical run](../../results/cpu7b_replica_service_benchmark_20261211_2335.txt)
started both replicas, returned healthy HTTP status and completed two warmups
and one measured request. That one request reported 3.847 output tokens/s
including prefill, 5.338 post-first tokens/s over its client-observed
generation window, 1.929 seconds to first visible text, 1.653 seconds target
prefill, 0.211 seconds draft prefill and 5.394 coordinator decode tokens/s.
These are one short sample, not a throughput or reliability benchmark.

At 23:31:13 on 2026-12-11, rpi8c logged `Undervoltage detected!`. The
monitor stopped the run during the two-request attempt, so no complete
two-, three- or four-request measurements were obtained. The kernel logged
`Voltage normalised` at 23:31:17 and the subsequent status had no current
throttle bits, but this does not establish that the power problem is resolved.
Post-stop inspection found no test workers, coordinators or replica server;
AXCL CMM was 18/7040 MiB and the process table was empty. Do not resume tests
until the power issue is addressed; see the subsequent retest below.

### Two-replica service retest after power change

The owner moved rpi8c from UPS power to direct board power and rebooted.
After the owner stopped the AXCL-using TTS service and fixed its log
permissions, the [first retest attempt](../../results/cpu7b_replica_service_benchmark_20261212_0812.txt)
stopped at startup when the SSH tunnel reset a health-check connection before
the server was ready. No requests were measured; cleanup returned AXCL to
18/7040 MiB. The [retry](../../results/cpu7b_replica_service_benchmark_20261212_0813.txt)
completed with the same two-replica topology and settings described above.

Each row is one batch of simultaneous short requests, each capped at 24
completion tokens. Output rate includes prefill and queueing; the post-first
rate divides all post-first tokens by the interval from the earliest visible
text to the last completion. That interval can still include other requests'
prefill, queueing or idle gaps, so it is not pure aggregate decode throughput.
TTFT is client-observed and includes queueing; decode is the individual
coordinator-reported post-first-token rate.

| Concurrent requests | Output tokens/s including prefill | Post-first tokens/s over generation window | TTFT range (s) | Queue wait range (s) | Per-request decode range (tokens/s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.870 | 5.294 | 1.858 | <0.001 | 5.298 |
| 2 | 6.509 | 7.772 | 1.456–2.149 | <0.001 | 3.887–4.761 |
| 3 | 4.828 | 5.129 | 1.460–10.249 | <0.001–8.290 | 3.337–4.940 |
| 4 | 6.082 | 6.404 | 1.419–9.768 | <0.001–8.294 | 3.314–4.601 |

Target prefill per request ranged from 1.166 to 1.891 seconds, and draft
prefill from 0.171 to 0.247 seconds across the measured batches. Both prompts
produced the same text on both replicas as their respective warmups; this is
text parity for two short prompts, not an independent token-ID or quality
validation. No shared-worker scheduler was involved. These individual samples
do not establish a performance ceiling, sustained throughput or reliability.

All workers exited successfully; post-test checks found no test processes and
AXCL CMM was 18/7040 MiB with an empty process table. Sampled throttle flags
remained `0x0` on all four Pis, sampled temperature peaked at 65.9 C and no
monitored kernel errors were reported. The brief run does not establish
long-term power stability. Failure recovery, longer prompts and sustained
operation remain unverified.

### Sustained two-replica workload and worker failure

The [monitored experiment](../../results/cpu7b_replica_sustained_20261212.py)
ran 15 batches over 933.969 seconds, after two warmups, with the same topology
and thread placement as the short retest. It used the two longer coding
prompts as raw HTTP prompts (133 and 142 tokens), a 512-token context and
96-token completion limits. Thirteen batches had two simultaneous requests;
one each had three and four. All 33 requests reached 96 completion tokens.
The [full log](../../results/cpu7b_replica_sustained_20261212_0831.txt)
contains each request's TTFT, queue wait, completion time, prefill and decode
statistics. This is a bounded test of two repeated prompts, not a coding
quality evaluation or a continuous two-request-only run.

| Concurrent requests | Batches | Aggregate output tokens/s, including prefill and queueing | TTFT range (s) | Queue wait range (s) | Completion time range (s) | Per-request decode range (tokens/s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 13 | 3.350–3.532; median 3.446 | 22.783–25.792 | <0.001 | 50.087–57.311 | 2.989–3.499 |
| 3 | 1 | 2.897 | 23.141–73.132 | <0.001–50.380 | 50.458–99.419 | 3.104–3.615 |
| 4 | 1 | 3.466 | 24.273–79.558 | <0.001–54.365 | 54.069–110.790 | 3.042–3.437 |

Two-request target prefill ranged from 19.700 to 22.265 seconds and draft
prefill from 2.997 to 3.793 seconds per request. Per-request decode rates
are coordinator-reported post-first-token timings. Aggregate generation-window
rates for the two-request batches ranged from 5.503 to 6.369 tokens/s, but
still include periods in which another request may be prefilling or idle.
Synchronized decode-only aggregate throughput was not measured.

Both prompts yielded matching text across both replicas and after recovery;
this is not an independent token-ID parity test. The completions stopped at
the requested limit and were not evaluated for functional correctness.

After the timed run, the experiment terminated its own rpi5b target worker.
The affected request reported `cluster reset failed`, while another request
completed on the surviving replica. **The service's `/health` continued to
return HTTP 200 and `ok` even after the failed request**, because it checks
coordinator process liveness rather than target-worker connectivity. No
automatic recovery was demonstrated. A complete shutdown and restart of the
temporary worker and server processes restored both replicas; a two-request
recovery batch matched the warmup text. No Raspberry Pi was rebooted.

Across 116 health samples per host, all throttle flags remained `0x0` and no
monitored kernel errors were reported. Maximum sampled temperatures were
65.3 C on rpi5d, 63.7 C on rpi58, 78.5 C on rpi8c and 70.8 C on rpi5b;
the monitor's stop threshold was 80 C, leaving little sampled thermal margin
on rpi8c. Available memory stayed above 5.4 GiB on each host and sampled swap
did not materially increase. The monitor checked the worker SSH sessions,
server and tunnel, not each coordinator process directly. Test processes
exited and AXCL returned to 18/7040 MiB with an empty process table. These
observations do not establish
unattended reliability or safety under longer or hotter workloads.

#### Local replica failure isolation

The local [replica pool](../../server/replica_pool.py) now quarantines a
replica after an observed generation error, even if its coordinator process
remains alive. New requests are assigned to a healthy replica, queued requests
on the failed replica fail explicitly, and partial streams are not replayed.
Focused simulated tests cover these cases and HTTP health changing to 503.
The isolated Pi deployment was not updated or physically retested.

This does not detect a disconnected target worker before a request observes
the failure, and it does not restart workers or clear quarantine. Safe
automatic recovery requires explicit ownership and supervision of remote
worker processes. The local prefill work described below is separate from
replica recovery.

### Native CPU-draft prefill pipelining

The native coordinator now offers opt-in `--prefill-chunk N`, with up to two
target chunks in flight. The default `0` retains unchunked prefill. The
two-replica server forwards the option when enabled; it requires an updated
native coordinator. An isolated CPU-only build passed native default-protocol,
batch-prototype and speculative pipelined-prefill parity tests, including
prompt lengths 31, 32, 33 and 65. The Pi experiment built a separate coordinator
without changing the existing runtime.

The [first comparison](../../results/cpu7b_cpu_prefill_pipeline_20261212_0930.txt)
used one target replica: rpi5d/rpi58 with four target threads, CPU draft on
rpi8c with two threads, 512-token context and two coding prompts of 153 and
162 tokens. Each request generated 48 tokens. The
[chunk-size comparison](../../results/cpu7b_cpu_prefill_pipeline_20261212_0934.txt)
and [additional comparison](../../results/cpu7b_cpu_prefill_pipeline_20261212_0940.txt)
used the same configuration. Every output token matched the recorded
CPU-target reference. Times below are seconds; total is coordinator time,
not HTTP TTFT.

| Chunk | Prompt tokens | Target prefill | Draft prefill | Total |
| ---: | ---: | ---: | ---: | ---: |
| 0 (unchunked) | 153 | 22.819 | 2.505 | 37.872 |
| 0 (unchunked) | 162 | 24.051 | 2.656 | 39.341 |
| 32 | 153 | 15.025 | 2.478 | 29.611 |
| 32 | 162 | 14.937 | 2.653 | 30.431 |
| 64 | 153 | 16.402 | 2.487 | 31.178 |
| 64 | 162 | 17.109 | 2.683 | 32.374 |
| 16 | 153 | 13.397 | 2.525 | 28.069 |
| 16 | 162 | 14.090 | 2.659 | 29.499 |
| 32, repeat | 153 | 14.280 | 2.489 | 29.064 |
| 32, repeat | 162 | 15.227 | 2.651 | 30.824 |
| 16, repeat | 153 | 13.384 | 2.521 | 28.004 |
| 16, repeat | 162 | 14.290 | 2.663 | 29.819 |
| 8 | 153 | 13.245 | 2.502 | 28.128 |
| 8 | 162 | 14.094 | 2.635 | 29.168 |
| 24 | 153 | 14.183 | 2.504 | 28.906 |
| 24 | 162 | 14.494 | 2.643 | 29.846 |

Relative to the unchunked single samples, chunk 16 reduced target prefill by
41.3% and 41.4%, and total coordinator time by 25.9% and 25.0%. These are
short sequential cross-run comparisons, not sustained or two-replica results.
Chunks 8 and 16 were close in these samples; the data does not establish a
generally optimal chunk size.
The [experiment harness](../../results/cpu7b_cpu_prefill_pipeline_20261212.py)
records timing and checks token IDs. Sampled throttle flags stayed `0x0`, peak
temperature was 67.5 C, workers exited and AXCL CMM returned to 18/7040 MiB.
No Pi was rebooted. Functional coding quality, broader contexts and
concurrent-replica speed remain unverified.

#### Two-replica prefill comparison interrupted

A [separate two-replica HTTP comparison](../../results/cpu7b_two_replica_prefill_20261212_0952.txt)
completed an unchunked warmup and two measured batches of two 96-token
requests. The two measured aggregate output rates, including prefill, were
3.460 and 3.491 tokens/s. The chunk-16 service started, but its warmup did
not complete. During cleanup, SSH timed out to rpi5d and rpi5b; the original
monitor trigger is not established because later cleanup errors masked it.
No concurrent chunk-16 result was obtained.

Afterward rpi5d was reachable with boot time 09:42:42 on 2026-12-12, indicating
an unexpected reboot during the test. No reboot command was issued. Its prior
kernel journal was unavailable, so the cause is unknown. rpi5b remained
unreachable at both known addresses, and cleanup of its test worker could not
be verified. The last sampled rpi8c temperature was 78.5 C with throttle
status `0x0`; AXCL returned to 18/7040 MiB and the other reachable hosts had
no remaining test workers. The cause remains unknown; a later monitored
comparison on the reconfigured cluster is recorded below.

#### Replacement node CPU deployment

On 2026-12-12, rpi4-4 identified itself as an 8 GiB Raspberry Pi 5.
The CPU project sources, service tokenizer and 0.5B CPU draft were installed
under `/home/pi/dev/littlebit.axcl`; the draft's 291 file checksums matched
the OMEN source. A [monitored wired copy](../../results/cpu7b_copy_rpi4_4_20261212_210323.txt)
of the full 7B CPU bundle from rpi5d matched all 340 file checksums. During
the copy, sampled temperatures peaked at 49.9 C on rpi5d and 48.8 C on
rpi4-4; both reported `throttled=0x0`.

The CPU-only worker, coordinator and CLI were built from the current source
on rpi58 and installed with the `-prefill-20261212` suffix in the node's
`bin` directory. The [build log](../../results/cpu7b_rpi4_coordinator_build_20261212_210520.txt)
records the isolated build and health readings. The coordinator exposes
`--prefill-chunk`; the service's pinned tokenizer was installed in the new
`.venv-cpu-service-20261212` environment, without changing an existing
Python environment. Binary checksums, dynamic linkage and service help/import
were checked. No inference or cluster service was started as part of this
installation, so functional and performance validation remain open.

rpi5b was reachable again and had rebooted since the interruption; the
previously recorded test PID was absent. The cause of rpi5d's earlier reboot
remains unknown.

#### Two-replica prefill comparison on four wired Pi 5s

At the owner's request, the interrupted comparison was repeated with
rpi5d/rpi58 and rpi4-4/rpi5b as independent 14/14 target replicas, with wired
activation links. Both coordinators and 0.5B CPU drafts ran on rpi4-4. The
[new harness](../../results/cpu7b_two_replica_wired_20261212.py) monitored
host health and boot IDs; its [log](../../results/cpu7b_two_replica_wired_20261212_211625.txt)
contains a warmup and two measured two-request batches for each prefill mode.
Requests used the same 133- and 142-token prompts and 96-token completion
limits as the prior HTTP test.

| Target prefill chunk | Measured aggregate output including prefill (tokens/s) | Target prefill per request (s) | TTFT (s) |
| ---: | ---: | ---: | ---: |
| 0 | 3.695–3.754 | 18.804–21.139 | 20.925–23.763 |
| 16 | 4.557–4.573 | 11.587–12.030 | 13.933–14.322 |

Each completion reached 96 tokens and its text matched the previously recorded
reference. This is text parity, not independent token-ID parity or a coding
quality evaluation. The two measured batches per mode are short, and replica
assignment varied; these results do not establish sustained performance.
The generation-window rates in the log may include another request's prefill
or idle time and are not synchronized decode-only throughput.

Across 29 health samples per node, maximum temperatures were 63.7 C on
rpi5d, 63.7 C on rpi58, 66.4 C on rpi4-4 and 70.3 C on rpi5b. All sampled
throttle flags were `0x0`, boot IDs were unchanged, and the temporary workers,
coordinators, HTTP server and tunnel exited. No AXCL session was used. This
short rerun did not reproduce rpi5d's earlier reboot or establish its cause.
It did not repeat the 15-minute sustained workload or worker-failure test.

#### Four-Pi prefill chunk sweep

The [monitored sweep](../../results/cpu7b_chunk_sweep_20261212.py) used the
same four-Pi topology, 512-token context, two prompts and 96-token limits as
the preceding comparison. It ran chunk sizes in order 16, 8, 32, 64, with
one warmup and ten measured two-request batches per size. The interval from
the first warmup start to the last measured completion was 1,941.8 seconds.
The [log](../../results/cpu7b_chunk_sweep_20261212_212822.txt) contains all
request and resource samples. All 88 requests produced 96 tokens and matched
the recorded reference text; token-ID parity was not independently checked.

| Chunk | Combined output including prefill (tokens/s) | Per-request decode (tokens/s) | TTFT (s) | Completion p95 (s) | Target prefill (s) | Draft prefill (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 4.460 | 3.432 | 13.861 | 43.874 | 11.470 | 2.383 |
| 16 | 4.488 | 3.447 | 14.150 | 43.702 | 11.760 | 2.381 |
| 32 | 4.357 | 3.454 | 15.071 | 44.894 | 12.676 | 2.386 |
| 64 | 4.175 | 3.411 | 17.155 | 47.156 | 14.811 | 2.335 |

Values are means except completion p95, which uses the nearest-rank method
over only 20 requests per chunk and is therefore indicative rather than a
reliable tail-latency estimate. Combined output includes prefill and any
queueing; it is not synchronized decode-only throughput. The same two prompts
were repeated and the chunk order was fixed, so the small difference between
chunks 8 and 16 is not conclusive. Keep chunk 16 as the known-good baseline.

The table below gives host-wide CPU utilization and `eth1` receive/transmit
throughput in KiB/s, averaged over measured-phase sampling intervals. These
are system/interface counters, not process- or model-only measurements; they
include monitoring and any other host traffic.

| Chunk | rpi5d CPU%, RX/TX | rpi58 CPU%, RX/TX | rpi4-4 CPU%, RX/TX | rpi5b CPU%, RX/TX |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 42.0%, 14.3/328.5 | 50.3%, 93.2/173.2 | 56.1%, 5.1/91.7 | 47.7%, 499.5/13.4 |
| 16 | 41.9%, 14.1/327.6 | 49.7%, 91.9/172.9 | 57.3%, 5.1/94.7 | 48.2%, 503.0/13.3 |
| 32 | 41.4%, 14.3/327.6 | 49.1%, 92.3/172.7 | 54.1%, 4.6/87.9 | 45.5%, 496.0/13.1 |
| 64 | 38.2%, 14.4/319.3 | 46.1%, 83.6/173.4 | 52.9%, 4.5/85.9 | 44.3%, 494.6/13.1 |

| Chunk | rpi5d max C | rpi58 max C | rpi4-4 max C | rpi5b max C |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 64.2 | 64.8 | 68.1 | 71.4 |
| 16 | 64.8 | 64.8 | 67.5 | 70.8 |
| 32 | 65.3 | 64.2 | 68.6 | 70.3 |
| 64 | 66.4 | 63.1 | 68.1 | 69.2 |

All 171 health samples per host reported `throttled=0x0`; boot IDs remained
unchanged and all temporary processes exited. The coordinator reports
verification round-trip time, including target computation and transport:
its mean sum per request was 23.422, 23.251, 23.270 and 23.350 seconds for
chunks 8, 16, 32 and 64 respectively. **Worker synchronization time was not
isolated**: the existing protocol does not expose it, and verification
round-trip time must not be interpreted as synchronization overhead.

#### CPU-draft prefill overlap on one wired replica

The separate [prototype](../../results/cpu7b_cpu_prefill_overlap_20261212.py)
and [guarded probe](../../results/cpu7b_cpu_prefill_overlap_probe_20261212.py)
compared serial and concurrent CPU-draft prefill with the same chunk-16
target pipeline. The target spanned rpi4-4 and rpi5b (14/14 layers, four
threads each); the two-thread CPU draft was a separate worker on rpi4-4.
The experimental Python coordinator differs from the native service.

After two 16-token warmups, each mode ran twice for each of the 153- and
162-token prompts with a 48-token completion limit and 512-token context.
All ten outputs matched their recorded reference token IDs. Prefill wall
time excludes cache reset; total below is prefill plus decode, not HTTP
latency.

| Prompt tokens | Serial prefill (s) | Overlap prefill (s) | Serial total (s) | Overlap total (s) |
| ---: | ---: | ---: | ---: | ---: |
| 153 | 15.138, 15.195 | 14.347, 14.622 | mean 26.687 | mean 26.168 |
| 162 | 16.012, 16.144 | 15.192, 15.175 | mean 28.015 | mean 27.298 |

Concurrent target and draft timings overlap and must not be summed. Mean
target prefill increased from 12.747 to 14.484 seconds for the first prompt
and from 13.494 to 15.183 seconds for the second; draft prefill increased
from 2.419 to 3.243 and from 2.584 to 3.345 seconds, respectively. These
results are consistent with resource contention but do not isolate its
cause. The small, bounded single-replica samples do not demonstrate a
two-replica service speedup or establish an optimal implementation.

All 22 samples per Pi reported `throttled=0x0` and 2.5 Gb/s Ethernet over
5 Gb/s USB. Peak temperatures were 47.2 C, 49.9 C, 67.5 C and 70.8 C on
rpi5d, rpi58, rpi4-4 and rpi5b; boot IDs were unchanged. No new monitored
kernel errors or network error/drop counter changes occurred. rpi5b's six
pre-existing transmit drops did not increase. All three workers and the
coordinator exited; no AXCL session was used. The
[log](../../results/cpu7b_cpu_prefill_overlap_probe_20261212_225925.txt)
contains the timings and health samples. Focused simulated tests cover
chunk boundaries, acceptance/rejection, actual overlap and paired errors.
The production coordinator and chunk-16 default were not changed.

#### Two-replica CPU-draft overlap and placement

The isolated [coordinator](../../results/cpu7b_two_replica_overlap_coord_20261213.py)
and [guarded probe](../../results/cpu7b_two_replica_overlap_probe_20261213.py)
used two 14/14 target replicas, chunk 16, four threads per target worker,
two per draft and 512-token context. The same 133- and 142-token prompts,
96-token completion limit, one two-request warmup and ten measured
two-request batches were used for each configuration, in the order shown.
Both coordinators ran on rpi4-4. The relocated drafts ran on rpi5d and
rpi5b, respectively; the other configurations placed both on rpi4-4.
For the affinity test the drafts were pinned to cores 0-1 and 2-3; the
rpi4-4 target still had access to all four cores.

| Configuration | Combined output tok/s | Decode tok/s, prompt 1 / 2 | Mean TTFT (s) | Mean completion (s) | p95 completion (s) | Mean target / draft prefill (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Serial, local drafts | 4.492 | 3.577 / 3.348 | 14.236 | 41.712 | 43.669 | 11.829 / 2.399 |
| Overlap, local drafts | 4.466 | 3.604 / 3.374 | 13.285 | 40.556 | 43.861 | 13.276 / 4.004 |
| Overlap, relocated drafts | 4.830 | 3.771 / 3.500 | 12.770 | 38.941 | 39.978 | 12.762 / 2.547 |
| Overlap, pinned local drafts | 4.423 | 3.549 / 3.342 | 13.354 | 40.957 | 43.973 | 13.346 / 4.594 |

Combined throughput is 1,920 output tokens divided by the sum of ten batch
wall times; decode is 95 tokens divided by each request's measured decode
time. TTFT and completion are measured from the direct SSH request, not
HTTP. The coordinator emits the first token when both prefills finish, then
buffers the remaining tokens until generation completes; intermediate
streaming latency is not measured. The first decoded token is whitespace
for one prompt. Target and draft prefill durations overlap and must not be
summed. p95 is nearest-rank over 20 requests. Fixed configuration order,
two repeated prompts and no uncertainty estimate limit generalization. All
88 outputs, including warmups, exactly matched the serial output token IDs
and their decoded text matched the earlier recorded references.

Measured-phase host-wide CPU utilization was:

| Configuration | rpi5d | rpi58 | rpi4-4 | rpi5b |
| --- | ---: | ---: | ---: | ---: |
| Serial, local drafts | 40.0% | 49.9% | 58.8% | 48.9% |
| Overlap, local drafts | 39.8% | 49.1% | 59.3% | 49.0% |
| Overlap, relocated drafts | 49.8% | 52.8% | 46.5% | 60.0% |
| Overlap, pinned local drafts | 39.7% | 49.1% | 59.4% | 48.6% |

These are interval-weighted host-wide counters and include monitoring and
other activity. The unrestricted target and both local draft workers were
observed with affinity 0-3; a separate snapshot verified the pinned
configuration for every worker thread. Prefill slowdowns and the improved
relocated result are consistent with contention, but do not identify its
cause. The exposed ARM PMU cache and bus events are not direct DRAM
bandwidth measurements; memory-bandwidth contention was not established.
Average measured-phase interface traffic across all configurations was at
most 273 KiB/s RX or 173 KiB/s TX on any one interface; these host/interface
counters include unrelated traffic and are not isolated worker traffic.

Across all runs, sampled peak temperatures were 65.9, 65.3, 68.1 and 73.0 C
for rpi5d, rpi58, rpi4-4 and rpi5b. Every sampled throttle value was
`0x0`; all links reported 2.5 Gb/s over 5 Gb/s USB, boot IDs remained
unchanged, and no new monitored kernel errors or network error/drop counter
changes occurred. rpi5b's six pre-existing transmit drops did not increase.
Workers and coordinators exited cleanly; no AXCL session was used.

Logs: [serial](../../results/cpu7b_two_replica_overlap_serial_20261213.txt),
[local overlap](../../results/cpu7b_two_replica_overlap_concurrent_20261213.txt),
[relocated](../../results/cpu7b_two_replica_overlap_relocated_20261213.txt)
and [pinned](../../results/cpu7b_two_replica_overlap_affinity_20261213.txt).
The
[affinity snapshot](../../results/cpu7b_two_replica_affinity_thread_snapshot_20261213.txt)
records the tested core masks. The native service, default chunk and draft
placement were not changed.

### Longer coding-prompt profile

The [long-prompt probe](../../results/cpu7b_long_coding_probe_20261211.py)
uses the local 7B tokenizer and chat-format coding requests of 153 and 162
tokens, with a 48-token generation limit and context capacity 512. The
prototype targets use four threads; the coordinator and draft use two.
Each mode obtained a fresh single-node reference, and all 48 output IDs for
each prompt matched across references, greedy and speculative runs.

| Prompt tokens | Mode | Target prefill s | Draft prefill s | Decode tokens/s | Total s | Accepted / proposed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 153 | greedy | 22.783 | — | 2.135 | 44.810 | — |
| 153 | speculative | 22.761 | 3.422 | 3.893 | 38.265 | 32 / 42 |
| 162 | greedy | 24.100 | — | 2.141 | 46.068 | — |
| 162 | speculative | 24.376 | 3.621 | 3.736 | 40.588 | 32 / 45 |

These are individual sequential samples, not a workload-wide speed estimate.
Speculative decode was 1.82x and 1.75x greedy, but total request time fell
only 14.6% and 11.9% because target prefill alone accounted for roughly 60%
of speculative request time. Draft prefill is currently performed after
target prefill; overlapping the two is an untested candidate, with a maximum
ideal saving bounded by the measured 3.4-3.6 seconds before contention and
other overheads. The target pipeline currently sends the entire prompt as one
request, so overlapping target stages across prompt chunks is another candidate
requiring protocol and correctness work. Neither optimization has been built
or measured.

A separate [GDB-instrumented request](../../results/phase8_cpu7b_long_gdb_attention_20261211_1537.txt)
generated 16 reference-identical tokens. On rpi58, four width-four decode
calls at positions 153-163 averaged 384.8 ms for the 14-layer
`forward_hidden` call. Across the 56 attention calls within each, the
[instrumented attention timings](../../results/phase8_cpu7b_long_gdb_attention_rpi58_20261211_1537.txt)
averaged 64.3 ms in total. These are debugger-instrumented wall times, with
breakpoint overhead especially affecting the short attention calls; they
cannot establish uninstrumented component percentages or prefill cost.
No longer-context attention speedup is claimed.

A second [instrumented request](../../results/phase8_cpu7b_long_gdb_prefill_20261211_1540.txt)
used the 153-token prompt and matched 16 reference tokens. Its full-prompt
first-stage `forward_tokens` took
[10.964 s](../../results/phase8_cpu7b_long_gdb_prefill_rpi5d_20261211_1540.txt),
then the second-stage `forward_hidden` took
[11.788 s](../../results/phase8_cpu7b_long_gdb_prefill_rpi58_20261211_1540.txt);
the output head took 32 ms, versus 22.831 s coordinator target prefill.
These are debugger-instrumented wall times. The current pipeline passes the
whole prompt between stages, so their prefill work is serial. Chunked
pipelining could overlap it, but the result depends on chunk size, network
and scheduling overhead and is not predicted by these timings alone.

The evidence prioritizes **improving prompt prefill**, including
testing target-stage chunk pipelining and draft-prefill overlap, before
assuming that decode attention or changing speculative width will give the
largest end-to-end benefit. Broader prompts, longer positions, rejection and
rollback cases, and model quality still require validation. In particular, the
first truncated generated answer used `intervals.sort`, contrary to the
prompt's no-mutation requirement: token parity is not functional correctness.
Raw [greedy](../../results/phase8_cpu7b_long_coding_greedy_20261211_1527.txt)
and [speculative](../../results/phase8_cpu7b_long_coding_spec_20261211_1527.txt)
results retain the prompts and output. All workers stopped; rpi8c returned to
18/7040 MiB CMM and an empty process table. The status utility reported its
nonfatal log-file permission warning.

### Isolated prefill pipelining experiment

The [experimental coordinator](../../results/cpu7b_prefill_pipeline_proto_20261211.py)
uses existing CPU worker binaries and sends at most two prompt chunks in
flight. Chunks are multiples of four tokens except for the final remainder,
preserving the batch grouping of the tested prototype. Each chunk still
computes an output head, including intermediate chunks. This standalone
Python experiment supports greedy decoding only; it is not integrated into
the native or speculative coordinator.

The existing local 0.5B binaries passed
[integration tests](../../tests/integration/test_prefill_pipeline_proto_20261211.py)
on three stages, with chunk sizes 0 (unchunked), 4 and 8: five requests per
configuration matched the single-node reference, including resets, partial
chunks and a context-boundary prompt.

On rpi5d/rpi58, using the same Python coordinator on rpi8c in both variants,
the same 153- and 162-token coding prompts yielded these individual target
prefill measurements:

| Prompt tokens | Unchunked s | 32-token chunks s | Reduction |
| --- | ---: | ---: | ---: |
| 153 | 22.835 | 14.066 | 38.4% |
| 162 | 24.068 | 14.715 | 38.9% |

Both variants emitted eight reference-matching tokens per prompt, and greedy
decode rates remained about 2.14 tokens/s. These are two short, sequential
samples rather than sustained measurements. Raw
[unchunked](../../results/phase9_cpu7b_prefill_python_unchunked_20261211_1544.txt)
and [chunked](../../results/phase9_cpu7b_prefill_python_chunk32_20261211_1544.txt)
results and the [comparison harness](../../results/cpu7b_prefill_pipeline_compare_20261211.py)
record configuration and health. No native build was performed. More chunk
sizes, longer contexts, connection failures and speculative integration remain
unvalidated; the result must not be presented as a speculative end-to-end gain.

### AX8850 comparison and NPU draft availability

The existing M63 runtime was run with the same two coding prompts and 48-token
limits. It uses the full 7B target on the AX8850 and the 0.5B draft on CPU,
not the requested NPU draft. Its tokenizer file matched the CPU 7B tokenizer
by SHA-256. The
[new result](../../results/phase9_cpu7b_m63_coding_comparison_20261211_1600.txt)
records:

| Prompt tokens | Combined prefill s | Reported decode tokens/s | Request wall s |
| --- | ---: | ---: | ---: |
| 153 | 7.084 | 8.527 | 12.869 |
| 162 | 7.553 | 7.669 | 13.970 |

These are single samples. The NPU target uses a different INT4 quantization
layout from the CPU target, and their outputs diverged; token parity and
functional quality were not established. The NPU worker counts decode tokens
differently from the CPU coordinator, and its request wall time includes
client/SSH overhead; do not treat these as strictly matched timing boundaries.
Loaded CMM was 5,066/7,040 MiB. The worker exited, CMM returned to 18 MiB,
and the AXCL process table was empty.

The 24 compiled 0.5B layers and post model have now been downloaded to rpi8c
under `models/qwen_coder_05b_s4_ctx1024_download_20261211`, without replacing
the original directory. The embedding is linked from the original directory;
the tokenizer is a separate copy. All 33 draft files, including the embedding
and tokenizer files, passed the published SHA-256 manifest at repository
revision `95b6ee78beb5c9d374a18e1a8ba4039f7bc9b920`. This verifies file
integrity, not runtime compatibility or model quality.

The previously observed AXCL log-file permission error was resolved by the
user before testing. An isolated `axclInit` logging configuration had not
avoided that error; see the
[configuration probe](../../results/axcl_log_config_probe_20261211.py).
The documented
[model repository](https://huggingface.co/Seahop/Qwen2.5-Coder-7B-Instruct-AX8850)
provided the 24 draft layers and head (about 343 MiB).

#### 0.5B NPU draft with distributed 7B CPU target

The existing AXEngine Python runtime loaded the 0.5B model on the AX8850.
For one seven-token prompt, accelerated prefill and sequential decoding
produced the same eight greedy token IDs. Seven subsequent decode calls took
0.732 s and 0.730 s respectively. Loaded CMM was 399/7,040 MiB; after explicit
AXCL finalization it returned to 18 MiB with an empty process table. See the
[standalone result](../../results/phase10_npu05b_standalone_20261211_1603.txt).

An experimental, Python-only
[coordinator](../../results/cpu7b_npu_draft_proto_20261211.py) then used that
NPU draft with the existing rpi5d/rpi58 7B CPU batch-verification workers.
On the earlier two coding prompts it reproduced all 48 CPU-reference tokens
per prompt. Four focused simulated tests cover full, partial and zero
acceptance, rollback, and an accepted stop token. Raw
[comparison results](../../results/phase10_cpu7b_npu_draft_20261211_1605.txt)
show these single samples:

| Prompt tokens | NPU-draft decode tokens/s | Draft accepted / proposed | Earlier native CPU-draft decode tokens/s |
| --- | ---: | ---: | ---: |
| 153 | 2.746 | 31 / 48 | 3.893 |
| 162 | 2.443 | 29 / 54 | 3.736 |

Rates count 47 tokens decoded after the first token. The NPU-draft runs spent
5.746/6.333 s in draft decode versus 1.658/1.786 s for the earlier CPU draft.
These are not a controlled NPU-versus-CPU hardware comparison: the NPU uses
the older AXEngine host-cache runtime and a Python coordinator, the CPU draft
uses a native coordinator, and the draft quantization and acceptance differ.
The experimental coordinator processes prefill chunks sequentially rather
than using the earlier two-in-flight pipeline. Its target prefill took
23.022/24.602 s, plus 2.710/3.624 s for draft prefill.

All workers exited; CMM returned to 18 MiB and the AXCL process table was
empty. The samples do not establish a general slowdown for optimized NPU
drafting, a coding-quality result, or any 27B throughput. Broader rejection,
context, disconnect and failure handling remain unvalidated. The 2K
[M44C](../../benchmarks/m44c/README.md) co-resident 7B/0.5B runtime still lacks
its expected compiled 7B target and native executable on rpi8c; M63 remains a
separate 7B NPU-target, CPU-draft configuration.

#### Optimized native draft comparison

The approved experimental
[native NPU worker](../../results/npu05b_native_worker_20261211.cpp) reuses the
M44C decoder's device-resident KV cache, hidden-state chaining and shared
index/mask buffers. Its first three draft predictions and a rollback replay
matched the earlier NPU standalone result.

The [paired test](../../results/phase11_cpu7b_native_draft_matched_20261211_1615.txt)
used one Python coordinator, the same two 7B CPU target workers, the same
prompts and generation limits, and resident CPU and NPU drafts. The CPU draft
used two threads. The ordering was CPU/NPU for the first prompt and NPU/CPU
for the second. All four 48-token responses matched the CPU-target reference.
Decode rates count the 47 tokens after the first token:

| Prompt tokens | CPU draft decode tokens/s | NPU draft decode tokens/s | CPU / NPU draft prefill s | CPU / NPU total s |
| --- | ---: | ---: | ---: | ---: |
| 153 | 3.915 | 3.548 | 3.658 / 0.983 | 38.657 / 37.413 |
| 162 | 3.769 | 3.092 | 3.871 / 1.277 | 40.878 / 41.234 |

Totals sum measured target prefill, draft prefill and decode time, excluding
model loading. NPU draft acceptance was 31/48 and 29/54, compared with CPU
draft acceptance of 32/42 and 32/45. The two drafts use different quantized
models and transports (NPU worker pipes, CPU worker loopback TCP), so the
paired tests compare complete configurations, not isolated hardware speed.
They show faster NPU draft prefill but slower NPU-draft decode in these
single samples, not a general performance ranking. Target prefill here uses
sequential chunks rather than the earlier two-in-flight pipeline.

Six focused simulated tests cover draft protocol position handling, full,
partial and zero acceptance, rollback and an accepted stop token. All workers
exited; CMM returned to 18 MiB with an empty AXCL process table. Historical
Pi throttle flags remained `0x50000`; no current undervoltage or throttle
bits were set in sampled readings. Wider workload, repeatability, failure
handling and 27B performance remain unverified.

#### Experimental pipelined and concurrent speculative prefill

The opt-in [parallel coordinator](../../results/cpu7b_parallel_prefill_20261211.py)
combines two-in-flight, 32-token target chunks with concurrent target and
native NPU draft prefill. The original coordinator retains sequential prefill
by default. The experiment exposes four modes so the effects can be measured
separately. The timing for combined prefill is wall time, not the sum of
overlapping target and draft times.

Fresh isolated CPU builds on rpi8c and rpi58 each passed 7/7 CTest cases; the
rpi8c-built worker was copied to rpi5d and its SHA-256 verified. For each of
the two earlier coding prompts, all four modes emitted the same 48 tokens as
the recorded CPU-target reference. Modes ran baseline-to-combined for the
153-token prompt and in reverse order for the 162-token prompt:

| Prompt tokens | Mode | Prefill wall s | Request wall s |
| --- | --- | ---: | ---: |
| 153 | baseline | 24.155 | 37.678 |
| 153 | pipelined target only | 15.079 | 28.503 |
| 153 | concurrent draft only | 23.331 | 36.686 |
| 153 | combined | 14.267 | 28.045 |
| 162 | baseline | 25.696 | 40.676 |
| 162 | pipelined target only | 16.366 | 31.405 |
| 162 | concurrent draft only | 25.048 | 40.027 |
| 162 | combined | 14.963 | 30.059 |

These are individual samples. Request wall time excludes model loading and
includes coordinator transport; prefill wall time excludes reset. Combined
prefill was 40.9%/41.8% shorter, and full requests were 25.6%/26.1% shorter,
than their respective baselines. Decode was not pipelined and no decode
speedup is claimed. Functional coding quality is not established by token
parity. The
[first result](../../results/parallel_prefill_case0_20261211_1702.txt),
[second result](../../results/parallel_prefill_case1_20261211_1702.txt),
[rpi8c build](../../results/parallel_prefill_build_rpi8c_20261211_1702.txt)
and [rpi58 build](../../results/parallel_prefill_build_rpi58_20261211_1702.txt)
record the detailed samples.

The opt-in coordinator also passed a live OpenAI-compatible HTTP completion
and clean shutdown; see the [API result](../../results/parallel_prefill_api_20261211_1702.txt).
Focused simulated tests cover short and partial chunks, positions across 128
tokens, target/draft overlap, speculative rejection and simultaneous failures.
Both workers stopped and rpi8c returned to 18 MiB CMM with an empty process
table. No current throttle bits were reported in sampled health checks.
The experimental path remains default-off: broader prompt, context,
disconnect and failure coverage and sustained performance remain unverified.

#### Verification profile, speculative width and A76 assembly

The [GDB matrix probe](../../results/cpu7b_gdb_matmul_20261211_1726.py)
instrumented two four-position verification batches on the rpi58 tail.
The 14-layer stage took 427.1 and 422.9 ms under instrumentation; its
feed-forward gate/up/down matrix calls summed to 260.1 and 261.3 ms,
respectively. This includes debugger effects, so these are not uninstrumented
component shares. The profiled 16-token response matched the CPU reference.
See the [request](../../results/matmul_profile_request_20261211_1726.txt) and
[per-call timings](../../results/matmul_profile_tail_20261211_1726.txt).

Three speculative widths were then compared using concurrent pipelined prefill.
Each value is one sample; decode rates count 47 tokens after the first token.
All six 48-token responses matched the reference:

| Prompt tokens | Width | Decode tokens/s | Accepted / proposed | Request wall s |
| --- | ---: | ---: | ---: | ---: |
| 153 | 1 | 3.352 | 23 / 24 | 28.333 |
| 153 | 2 | 3.562 | 27 / 38 | 27.230 |
| 153 | 3 | 3.573 | 31 / 48 | 27.384 |
| 162 | 1 | 2.905 | 19 / 28 | 31.233 |
| 162 | 2 | 3.070 | 25 / 43 | 30.113 |
| 162 | 3 | 3.127 | 29 / 54 | 30.011 |

Width 3 had the fastest decode in both samples; this does not establish a
general optimum. See the [153-token](../../results/spec_width_case0_20261211_1726.txt)
and [162-token](../../results/spec_width_case1_20261211_1726.txt) records.

An isolated AArch64 assembly batch-four kernel was built with the same GCC 12,
`-O3 -mcpu=cortex-a76 -fopenmp` settings as the existing Pi C++ NEON kernel.
Both timings include activation quantization, four threads and identical
synthetic block32 INT4 weights. Three runs of seven alternately ordered pairs
per real MLP shape yielded these pooled medians:

| Input x output | C++ NEON ms | Assembly ms |
| --- | ---: | ---: |
| 3584 x 18944 | 5.187 | 5.352 |
| 18944 x 3584 | 5.119 | 5.258 |

All tested outputs were bit-identical to C++; a small case also matched the
scalar kernel. The first run had substantial scheduling noise (some samples
exceeded 16 ms); two repeat runs were less variable. These results establish
no speedup for this particular assembly implementation, not for all possible
assembly kernels, real weights, longer contexts or end-to-end inference. The
deployed worker was not modified. See the
[first](../../results/asm_batch4_rpi58_20261211_1726.txt),
[second](../../results/asm_batch4_rpi58_repeat1_20261211_1726.txt) and
[third](../../results/asm_batch4_rpi58_repeat2_20261211_1726.txt) raw runs.
No current throttle bits were reported and AXCL CMM returned to 18 MiB.

#### Experimental draft advance during verification

The opt-in coordinator can start the draft's final cache-advance decode
concurrently with target verification. Both operations finish before a
rejection rollback; if either fails, errors are reported and the request
is abandoned. This is one overlapping draft call, not general multi-cycle
lookahead. Sequential verification remains the default.

Two paired samples per prompt all produced the same 48 reference tokens:

| Prompt tokens | Mode | Decode tokens/s, two samples | Request wall s, two samples |
| --- | --- | --- | --- |
| 153 | sequential | 3.547, 3.483 | 27.458, 27.605 |
| 153 | overlap | 3.484, 3.607 | 27.632, 27.236 |
| 162 | sequential | 3.125, 3.127 | 29.875, 29.832 |
| 162 | overlap | 3.184, 3.202 | 29.702, 29.494 |

These are short, noisy samples, insufficient to establish a general speedup.
Overlapped draft and verification timing counters are not additive. Focused
tests exercised simultaneous start, rejection rollback, stop handling and
multiple failures. The
[153-token record](../../results/spec_overlap_case0_20261211_1726.txt) and
[162-token record](../../results/spec_overlap_case1_20261211_1726.txt) include
cleanup and health checks; AXCL CMM returned to 18 MiB.

#### CPU stage split and control network

The existing model shards permit moving the split without copying weights.
With the same 48-token prompts, combined prefill and width-three draft, the
14/14, 15/13 and 16/12 layer splits all matched the reference:

| Prompt tokens | Layers on rpi5d / rpi58 | Prefill wall s | Decode tokens/s | Request wall s |
| --- | --- | ---: | ---: | ---: |
| 153 | 14 / 14 | 14.449 | 3.485 | 28.005 |
| 153 | 15 / 13 | 14.084 | 3.556 | 27.373 |
| 153 | 16 / 12 | 14.497 | 3.520 | 27.898 |
| 162 | 14 / 14 | 14.960 | 3.130 | 30.021 |
| 162 | 15 / 13 | 14.938 | 3.127 | 30.017 |
| 162 | 16 / 12 | 15.944 | 3.093 | 31.184 |

These are individual samples, run in ascending split order for the first
prompt and descending order for the second; differences are not established
as repeatable. All runs returned to 18 MiB CMM. Raw records:
[153: 14/14](../../results/stage_split_case0_14_20261211_1726.txt),
[15/13](../../results/stage_split_case0_15_20261211_1726.txt),
[16/12](../../results/stage_split_case0_16_20261211_1726.txt);
[162: 14/14](../../results/stage_split_case1_14_20261211_1726.txt),
[15/13](../../results/stage_split_case1_15_20261211_1726.txt),
[16/12](../../results/stage_split_case1_16_20261211_1726.txt).

At inspection, rpi8c's Ethernet interface was down and its active address was
on Wi-Fi; the two CPU targets shared a separate wired subnet. A controlled
same-coordinator wired-versus-Wi-Fi comparison therefore requires a topology
change. The earlier wired-control experiment also changed coordinator
placement and cannot isolate network effects.

#### NPU target-layer offload assessment

The existing M63 full NPU 7B runtime and its layer-zero AXModel were confirmed
present on rpi8c. The [M63 report](../../benchmarks/m63/M63_REPORT.md) records
S4 group-128 weights, BF16 hidden states, and 5,066 MiB CMM for its complete
8K target. The distributed CPU target instead uses block32 INT4 and FP32
hidden state and caches. M63's executable loads all 28 target layers; it is
not a drop-in distributed single-layer worker.

Offloading therefore requires an explicit protocol adapter, BF16/FP32
conversion, NPU KV ownership and rollback, compatible prefill and verification
shapes, and measured co-residency with the NPU draft. Different quantization
means exact equality with the all-CPU target cannot be assumed; independent
hybrid greedy-reference and quality checks are required. No partial-layer
offload or throughput has been measured, and the historical full-NPU results
are not a measurement of this distributed configuration.

## 6. 7B CPU shard export

The exporter reads the original BF16 safetensors directly and writes LittleBit
block32 INT4 shards to a new destination. Preview each export first, use a
destination that does not already exist, and keep the original checkpoint
unchanged:

```sh
python3 tools/export_qwen7b_cpu_int4.py \
  --source models/7b_original \
  --dest models/cpu_qwen7b_stage0_test \
  --layers 0:14 --embed --dry-run

python3 tools/export_qwen7b_cpu_int4.py \
  --source models/7b_original \
  --dest models/cpu_qwen7b_stage1_test \
  --layers 14:28 --head --dry-run
```

Remove `--dry-run` only after verifying the source, available disk space and
NumPy availability on the chosen export host. The generated `export_manifest.json`
records per-tensor relative RMSE. These are weight-quantization measurements,
not model-quality or generation-equivalence evidence.

## 7. 32B CPU export preparation

The downloaded Qwen2.5-Coder-32B-Instruct checkpoint has 64 layers, hidden
size 5120, intermediate size 27648 and 8 KV heads. A structural check
verified all 14 safetensors shard headers and all 771 expected tensor shapes
and byte ranges; it did not checksum tensor contents. OMEN had 102 GiB free
at inspection.

The existing exporter accepts `--model-config 32b`; its default remains
`7b`. The following **dry run** validates all 771 source tensors without
creating an export:

```sh
python3 tools/export_qwen7b_cpu_int4.py \
  --source models/qwen2.5-coder-32b-instruct-bf16 \
  --dest models/cpu_qwen32b_dry_run_20261211 \
  --layers 0:64 --embed --head --model-config 32b --dry-run
```

The completed dry run estimated 21,551,730,688 bytes (20.07 GiB) for block32
INT4 weights and BF16 embeddings. This excludes KV caches, workspace, draft,
operating-system memory and any duplicated assets. It does not establish that
the model fits on any particular cluster.

An isolated real-checkpoint test exported only layer 0's 1024 x 5120 K
projection into a temporary file. The result was 3,276,800 bytes, with
reported relative RMSE 0.09296; three selected encoded blocks independently
matched the expected quantization. This is not a full model quality or
inference test. The original 7B full-plan dry run and focused exporter unit
tests also passed.

A matching 32B model configuration was built on OMEN in a separate CPU-only
build directory; all seven selected CTest cases passed. A single real
layer-zero bundle (304,812,032 bytes, without embedding or head) was exported
into the session workspace. On OMEN's x86 CPU, the worker processed four
synthetic hidden states: sequential versus batched output and rollback replay
had zero maximum absolute difference, and the worker exited cleanly. The
[export log](../../results/qwen32b_layer0_export_20261211_1915.txt) and
[worker log](../../results/qwen32b_layer0_verify_20261211_1915.txt) record
the test. This is not a BF16-reference fidelity or model-quality comparison.

Separate CPU-only ARM builds on rpi8c and rpi58 each passed 7/7 selected
CTest cases; after each build, rpi8c's idle CMM was 18 MiB. Compatible
workers were copied to rpi5d and rpi5b with matching checksums. These copied
workers have not been exercised with 32B weights. The
[rpi8c build log](../../results/qwen32b_build_rpi8c_20261211_1917.txt) and
[rpi58 build log](../../results/qwen32b_build_rpi58_20261211_1917.txt)
contain the build and health measurements.

A monitored full export was stopped during layer 17 when system-wide swap
use increased by 302,080 KiB (295 MiB) from its baseline, exceeding the
256 MiB monitoring limit. The sampled CPU temperature was 50.75 C and
MemAvailable was about 22.2 GiB at the stop; the cause of the swap increase
is not established. The exporter process exited, leaving a 5.1 GiB partial
directory, not a usable full model. The
[export log](../../results/qwen32b_full_export_20261211_1917.txt) and partial
bundle are retained.
Post-stop inspection showed approximately 22.2 GiB MemAvailable, 0.63 GiB
MemFree, 20.6 GiB cached, and 2.97 GiB swap in use; the Linux memory-pressure
60-second averages were approximately 1.5% for both `some` and `full`.
The exporter maps BF16 source tensors and writes the quantized output in
chunks, which can create file-cache churn, but these observations do not
identify the cause or owner of the swap increase. No memory policy or
other processes were changed.

After OpenCode and Chrome were closed, a second export to a new directory
stopped during layer 12 when system-wide swap usage rose by 344,608 KiB
(336.5 MiB) from its retry baseline, again exceeding the 256 MiB guard.
At the stop, sampled MemAvailable was 24.0 GiB and CPU temperature was
52.5 C; memory pressure remained observable after termination. The
[retry log](../../results/qwen32b_full_export_20261211_1930.txt) and its
3.5 GiB partial bundle are preserved; the bundle has no manifest and is
not a completed model. The cause of swap growth remains unconfirmed.
Between an earlier pre-retry process snapshot and a post-retry inspection,
two VS Code processes (PIDs 3912027 and 3913299) increased in combined
`VmSwap` by 373,656 KiB (about 365 MiB). These snapshots do not bracket the
export precisely, so they cannot establish which activity caused that growth.

A third export completed in `models/cpu_qwen32b_full_cpu_20261211_1933`.
Structural verification checked all 771 unique manifest paths and their file
sizes, all 64 layer directories, embedding and head ownership, and the total
of 21,551,730,688 bytes. It did not checksum tensor contents or validate model
inference. The [export log](../../results/qwen32b_full_export_20261211_1933.txt)
contains 51 host-health samples. Monitored available memory stayed above
23.8 GiB; CPU temperature peaked at 58.375 C; the 10-second full memory
pressure average peaked at 3.44%; and the system OOM-kill counter did not
change. System-wide swap usage increased from 2.94 GiB to 4.16 GiB at its
sampled peak. The revised monitor stopped on low available memory or swap,
sustained memory pressure, OOM events, insufficient disk or high temperature,
not swap growth alone.

For planning only, the exported layer-zero files total 290.69 MiB. The
current worker allocates FP32 K and V caches per owned layer at `max_pos`:
16 MiB per layer at 2048 positions. In a hypothetical sequential pipeline
of rpi8c/rpi5b/rpi58/rpi5d with 16/16/14/18 layers, embedding on rpi8c
and head on rpi5d, fully resident weights plus KV would respectively total
approximately 6.24/4.79/4.19/5.84 GiB. This estimate uses layer-zero sizes
for all layers and includes the entire mapped embedding and head; it
excludes workspaces, runtime, operating system, draft and other workloads.
Mappings do not establish residency, and neither fit nor absence of paging
has been measured.

For a planned 16/16/14/18 test, the rpi5b, rpi58 and rpi5d shards were
transferred over Ethernet and their 192, 168 and 218 files respectively
passed SHA-256 verification against OMEN. Deployment was stopped at the
user's request as the rpi8c Wi-Fi transfer began; its destination is
incomplete and rpi8c eth0 reported no carrier. The
[deployment log](../../results/qwen32b_deploy_20261211_1941.txt) records
the transfer and host health checks. No four-Pi inference was started.

An alternative, preliminary target-only test used OMEN for layers 0:16 and
rpi5b/rpi58/rpi5d for layers 16:32/32:46/46:64 over the wired network. No
draft was loaded. The same 17-token prompt was run twice, using batch-4 and
single-token prefill respectively. Both generated the same 16 token IDs:
the decoded text began, "Certainly! Below is a simple Python function named
`add` that takes two arguments". Prefill took 38.190 and 33.891 seconds,
and decode took 29.995 and 29.817 seconds for 15 post-prefill tokens,
or 0.500 and 0.503 tokens/s. These are two short, sequential samples with
different prefill modes and potentially different cache warmth, not a
controlled prefill-speed comparison or sustained throughput measurement.

All four workers exited with code 0; the NPU Pi CMM remained at 18 MiB
idle. Sampled system swap usage rose by about 189 MiB on rpi5b, 130 MiB on
rpi58 and 30 MiB on rpi5d between the first and final health samples.
These are host-wide numbers, not worker-specific attribution. The
[test log](../../results/qwen32b_wired_test_20261211_1940.txt) includes
tokens, timings and health samples. Internal prefill consistency is not
independent BF16 or token-reference parity. Complete code generation,
quality, paging-free residency and four-Pi throughput remain unverified.

After SSH access was enabled, the wired rpi4-4 reported Cortex-A72 and
approximately 2.9 GiB available memory. Its older A72 worker rejects
`--model-config` and cannot be used for this 32B model; the previous A76
build failed on this Pi with SIGILL. A compatible new build and an
appropriately bounded shard split require separate validation.

### 32B NPU draft experiments

The same OMEN and three wired Pi 5 target stages were tested with the existing
0.5B draft on the NPU Pi, using width-three speculative verification. Only
draft control and token messages crossed Wi-Fi; the 32B weights were not
transferred there. For each prompt the order was greedy, speculative,
speculative, greedy. All four output token streams matched for each prompt.

| Short prompt | Greedy decode tokens/s | Speculative decode tokens/s | Greedy request seconds | Speculative request seconds | Accepted proposals |
|---|---|---|---|---|---|
| 17-token prompt | 0.501, 0.505 | 0.705, 0.690 | 48.210, 47.553 | 39.233, 39.744 | 10/14, 10/14 |
| 22-token square-function prompt | 0.465, 0.465 | 0.765, 0.746 | 50.690, 50.168 | 39.530, 39.889 | 11/11, 11/11 |

These are paired short samples, not sustained throughput or independent
quality validation. The square-function response included Markdown fences
despite the prompt requesting only code. On the first prompt, speculative
decode spent 19.374/19.863 seconds in target verification and 1.888/1.866
seconds in draft calls. The logs include host health and token streams:
[first prompt](../../results/qwen32b_spec_compare_20261211_1955.txt) and
[square prompt](../../results/qwen32b_spec_compare_square_20261211_2000.txt).
AXCL was explicitly finalized, workers exited successfully and CMM returned
to 18 MiB idle. Broader contexts, rejection positions, model quality and
paging-free operation remain unverified.

A longer 57-token coding prompt was tested with a 40-token output limit
and 32-token prefill chunks. The first greedy run took 58.136 seconds
prefill and 78.175 seconds decode (0.499 tokens/s for 39 post-prefill
tokens), 136.314 seconds total. The output was cut off inside a docstring
and cannot establish functional correctness. The comparison was
deliberately interrupted during its first speculative run because the
latency was impractical; no longer-prompt speculative comparison completed.
The [log](../../results/qwen32b_long_compare_20261211_2011.txt) records
the interruption, stopped workers and NPU CMM returning to 18 MiB. The
interrupt cleanup signalled the draft; the AXCL finalization marker was
not captured in this run.

Host-wide swap-in counters increased during this test by 12 pages on rpi5b,
96 on rpi58 and 17 on rpi5d; swap-out increased by 154 pages on rpi58 and
one on rpi5d. These counters do not identify the processes responsible, and
they do not establish paging-free operation. The NPU Pi counters did not
change.

The same prompt was then used in a prefill-only probe on the existing wired
workers, with 16-token chunks. Serial prefill took 58.109 seconds and a
two-in-flight pipeline took 33.785 seconds, a 41.9% reduction in this
single serial-then-pipelined sample. Both produced the same first token as
the earlier greedy run. No further tokens were generated, so this is not
decode performance or full-generation parity evidence; ordering and cache
warmth may affect the comparison. The
[probe log](../../results/qwen32b_prefill_probe_20261211_2021.txt) records
the measurements and clean worker exits; NPU CMM remained at 18 MiB.
The generic `RESULT` chunk values in that log are test selectors, not the
actual chunk size, which is recorded in `PREFILL_COMPARE`.

For the same target split, a debugger-instrumented request matched the
16-token reference. Median stage times across 30 decode calls were 495 ms
on rpi5b, 416 ms on rpi58, and 522 ms on rpi5d, with another 44.8 ms
for the rpi5d head. Debugger overhead means these are not exact shares of
uninstrumented runtime. See the [request log](../../results/qwen32b_gdb_request_20261211_1958.txt)
and the stage logs for [rpi5b](../../results/qwen32b_gdb_rpi5b_20261211_1958.txt),
[rpi58](../../results/qwen32b_gdb_rpi58_20261211_1958.txt) and
[rpi5d](../../results/qwen32b_gdb_rpi5d_20261211_1958.txt).

The rpi5d-to-rpi58 wired link reported 2.5 Gb/s negotiated speed on both
ends. One three-second TCP stream measured 2.34 Gb/s receiver throughput;
ten ICMP pings averaged 0.234 ms round-trip. The stream reported 474 TCP
retransmissions, although sampled interface error/drop counters were zero.
This short, one-direction test does not measure application collectives or
prove tensor parallelism will be faster. The listener stopped, no current
throttle bits were observed, and the [raw output](../../results/cluster_32b_network_20261211_1914.txt)
was retained.

A separate bounded TCP echo probe sent 128 sequential 20,480-byte payloads
in each direction over the rpi5d-to-rpi58 wired link. The median round trip
was 0.394 ms, the 95th percentile 0.480 ms and the sum 53.385 ms. The payload
size equals one 5120-element FP32 32B hidden-state vector. The
[probe log](../../results/qwen32b_wired_rtt_20261211_2024.txt) records health
and clean listener exit. This is a two-node Python echo, not a four-node
all-reduce, and does not measure reduction work, contention, synchronization
or end-to-end tensor parallelism.

A subsequent four-rank FP32 star all-reduce probe used OMEN as the root and
the three wired Pi 5s as peers. It reduced and broadcast synthetic vectors,
and every rank checked every result. After eight warmups, 128 single-token
vectors of 5120 floats took 120.025 ms in total, with 0.906 ms median and
1.177 ms p95 per root-side operation. For four-token vectors of 20480 floats,
the same number took 424.758 ms, with 3.282 ms median and 3.594 ms p95.
The [probe log](../../results/qwen32b_collective_probe_20261211_2025.txt)
contains pre/post host health and successful peer exits. No model or NPU
session was loaded.

These are idle-network Python/NumPy star-collective samples, not measurements
of a 32B tensor-parallel worker. Root timings include its reduction and
validation but do not separately measure final peer validation; they cannot
predict performance under inference load or with a fourth Pi instead of
OMEN. A possible row-parallel attention output and MLP down projection would
require two such reductions per layer; the one-layer experiments below test
numerical behavior but are not a complete implementation.

### 32B tensor-parallel real-layer probe

An isolated prototype partitions the actual layer-32 Q/K/V and MLP gate/up
rows and the attention-output and MLP-down columns across four ranks. It
tests synthetic hidden states for a batch of four followed by three
single-position steps, then repeats after resetting the KV cache. The gate
is elementwise `rtol=0.002, atol=0.002`; this is not bitwise parity. The
input to each step is synthetic, rather than propagated from previous
layers, and only one layer is exercised.

The original distributed attention-output reduction failed the gate on
the batch-four step in both repeats even when all workers were ARM. Its
maximum final difference was 0.014541, with relative RMS 0.000487.
Attention-output rounding differed by at most 2.87e-6 and the diagnostic
found one changed quantized activation code per rank after normalization.
The [all-ARM control](../../results/qwen32b_tp_reduce_allarm_20261211_2049.txt)
contains the individual steps. The earlier mixed OMEN/Pi
[diagnostic](../../results/qwen32b_tp_wired_diag_20261211_2035.txt) also
failed against the OMEN reference. Independently, the unpartitioned ARM
and OMEN references failed the same gate on two positions
([comparison](../../results/qwen32b_tp_arm_reference_20261211_2037.txt)),
so not every observed cross-architecture difference is due to partitioning.
Against the Pi reference, the mixed-rank distributed projection failed both
batch-four repeats
([log](../../results/qwen32b_tp_wired_pi_reference_20261211_2038.txt)).

A second prototype gathers the four attention slices, calculates the full
original output projection on one worker and broadcasts the result; MLP
down-projection remains distributed. This uses computed attention, not
reference outputs. With four ARM worker processes on three wired Pi 5s
(two sharing rpi58), all eight steps passed the unchanged gate against
the rpi58 reference. The attention projection and post-normalization
matched exactly on these inputs; final max absolute difference was at most
1.91e-5. See the [all-ARM log](../../results/qwen32b_tp_central_allarm_20261211_2048.txt).
An all-OMEN test also passed
([log](../../results/qwen32b_tp_central_local_20261211_2045.txt)).
The mixed OMEN/three-Pi version still failed both batch-four repeats
against the Pi reference, with maximum difference 0.013187
([log](../../results/qwen32b_tp_central_wired_20261211_2045.txt)).
The separate forced-reference-attention test was a diagnostic oracle, not
an implementable solution.

These are narrow numerical experiments, not four-Pi or 64-layer inference,
token equality, model-quality, residency, or throughput validation. Two
workers shared one Pi, and the centralized projection serializes that
operation and requires access to the full projection weights; timings here
cannot establish a speedup. Isolated ARM binaries and the added shard were
checksum-verified over wired links. Experimental workers exited with code
zero and monitored host health remained within the probe limits. No NPU
session was started; post-test CMM was 18 MiB.

The same central-projection probe was subsequently built for the wired
4 GB Pi 4's Cortex-A72 in a new CPU-only directory. Its CPU build passed
6/6 CTest cases; the real layer-32 rank-zero shard's 12 binary files were
checksum-verified after transfer. The Pi 4 used the scalar matrix kernel
because the existing NEON kernel requires ARM dot-product instructions.
With the Pi 4 plus the three wired Pi 5s, all eight synthetic steps passed
the same tolerance against the rpi58 reference, with a maximum absolute
difference of 1.91e-5. Workers exited successfully, Pi 4 temperature and
throttle checks stayed within limits, and NPU CMM was 18 MiB after testing.
See the [build log](../../results/qwen32b_tp_rpi4_setup_20261211_2041.txt)
and [diagnostic log](../../results/qwen32b_tp_rpi4_central_20261211_2043.txt).

In a separate non-diagnostic run, six single-position probe steps measured
41.4–48.7 ms, while the preceding standalone rpi58 reference steps measured
26.9–29.4 ms. These are small, sequential, differently instrumented samples:
the four-Pi timing includes Python coordination and network exchanges,
whereas the reference timing is inside the layer function. They are not a
controlled full-model throughput comparison. Both modes passed the one-layer
gate, but the prototype does not establish full-model parity or useful
speedup. The [non-diagnostic log](../../results/qwen32b_tp_rpi4_central_nodiag_20261211_2044.txt)
contains the individual measurements.

The Pi 4 rank was then replaced with rpi8c, a Pi 5 connected over Wi-Fi;
the other three Pi 5s remained wired. Only the single 72.7 MiB rank-zero
shard and the small probe binary were transferred, at a rate limit of
2 MiB/s, and their SHA-256 checksums were verified. The
[diagnostic](../../results/qwen32b_tp_rpi8c_central_diag_20261211_2048.txt)
and [non-diagnostic](../../results/qwen32b_tp_rpi8c_central_nodiag_20261211_2048.txt)
runs both passed all eight one-layer steps. The maximum absolute
difference against the Pi 5 reference was 1.91e-5.

Subsequent OpenMP environment inspection showed defaults of one thread on
rpi8c and rpi5d and four on rpi58, rpi5b and the Pi 4. **Correction:**
the A76 binaries used in this experiment link the experimental batch kernel,
which explicitly requests four threads and overrides those defaults. The
Pi 4 build uses the original kernel and its OpenMP runtime default. The
earlier conclusion that rpi8c and rpi5d ran the A76 kernel with one thread
was incorrect.

The two configurations were repeated with `OMP_NUM_THREADS=4` and
`OMP_DYNAMIC=FALSE` explicitly set on every worker and the reference.
The six single-position samples averaged 32.27 ms with rpi8c versus
42.65 ms with the Pi 4, and both configurations passed all eight
one-layer checks. The rpi8c run preceded the Pi 4 run; these are short
samples that include coordinator and network overhead, and the Pi 4 uses
a scalar kernel. They do not establish full-model throughput or isolate
the effects of CPU versus network. See the [rpi8c log](../../results/qwen32b_tp_rpi8c_omp4_20261211_2049.txt)
and [Pi 4 log](../../results/qwen32b_tp_rpi4_omp4_20261211_2050.txt).

All experimental workers exited with code zero; no NPU session was
started, and CMM remained at 18 MiB in the sampled checks. rpi8c reported
historical throttle flags `0x50000` before testing and unchanged afterwards;
no current throttle bits or new matching kernel power, thermal or I/O
events were observed by the monitor. The historical flags predate this
test and do not establish when the events occurred.

An OMEN stand-in test replaced rpi8c's rank with the existing OMEN probe
while retaining the three wired Pi 5s and the centralized projection on
rpi58. Six single-position steps averaged 12.405 ms (11.125–13.327 ms),
compared with 32.273 ms in the earlier rpi8c/Wi-Fi run. These ordered
samples use the same one-layer probe but change both CPU and connection;
they are not a controlled CPU-only comparison or a full-model result.

The OMEN/Pi run failed the unchanged tolerance on both batch-four repeats
(maximum absolute difference 0.013187), although the six single-position
steps passed. It is therefore not a validated inference configuration.
The existing OMEN library was compiled without OpenMP, so setting
`OMP_NUM_THREADS=4` did not parallelize its matrix kernel; this is not an
optimized OMEN upper-bound measurement. All four workers exited zero,
sampled host health remained within probe limits, and NPU CMM was 18 MiB
afterward. The [test log](../../results/qwen32b_tp_omen_standin_omp4_20261211_2125.txt)
records the timings, failed gate and cleanup.

### Single-Pi 32B layer benchmark

The existing rpi58 A76 reference binary was timed on the complete real
layer 32, with the same experimental batch NEON/INT8-dot-product kernel
used by the tested cluster workers. Its input is synthetic and its KV
positions are 4, 5 and 6 after a four-position prefix. All 12 layer files
were SHA-256 checked against the local export. The export uses custom
signed INT4 blocks of 32 weights with FP32 scales and per-block INT8
activations; it is **not GGUF Q4_K_M**. No Q4_K_M performance or quality
comparison was made.

The probe requests four threads internally, so `OMP_THREAD_LIMIT` was set
to one or four to make the comparison meaningful. Eight short processes
per limit ran in alternating 4/1/1/4 order, each repeating after KV reset.
Across 48 single-position timings per limit:

| OpenMP thread limit | Median layer time | Mean | p95 |
|---|---:|---:|---:|
| 1 | 48.779 ms | 49.371 ms | 52.297 ms |
| 4 | 27.431 ms | 28.476 ms | 35.009 ms |

The median improved by approximately 1.78x, not 4x. All measured outputs
were finite and bitwise identical across runs, resets and thread limits;
this is not independent model-quality or token-parity validation. The
[benchmark log](../../results/qwen32b_single_layer_benchmark_20261211_2154.txt)
contains each sample, checksum and health reading, and the
[benchmark driver](../../results/qwen32b_single_layer_benchmark_20261211_2150.py)
records the procedure. An earlier environment-only
[run](../../results/qwen32b_single_layer_benchmark_20261211_2152.txt)
did not enforce one thread and must not be used for a one-versus-four
comparison.

As an illustration only, 64 times the four-thread median is 1.756 s,
or about 0.57 tokens/s before the head and other overhead, assuming
identical warm layer costs. A rate of 0.1 tokens/s corresponds to 156.25 ms
per layer if all 10 seconds are attributed evenly to 64 layers. The
measured warm single layer is faster than that, but it does not rule out
0.1 tokens/s for a full model: approximately 20.07 GiB of weights cannot
all reside in an 8 GiB Pi, and paging, longer contexts, other layers and
the head were not tested. No full-model throughput was measured here.
Pi health checks showed no current throttle, new OOM, swap-in or swap-out
events during this short test; host counters are not process-specific.
No NPU session was started and CMM remained at 18 MiB afterward.

### Sustained streaming HTTP comparison

The guarded [probe](../../results/cpu7b_http_sustained_probe_20261213.py)
compared the experimental serial local-draft and relocated-overlap Python
coordinators using the existing HTTP server and replica pool. It alternated
raw and ChatML versions of two coding tasks, with two simultaneous requests,
chunk 16, context 512 and a 96-token completion limit. The configurations ran
in fixed order, not as randomized trials. This is not the native production
coordinator.

| Metric | Serial | Relocated overlap |
| --- | ---: | ---: |
| Measured duration (s) | 615.202 | 616.884 |
| Batches / requests | 14 / 28 | 15 / 30 |
| Generated tokens/s, including prefill | 4.369 | 4.669 |
| Non-special tokens/s | 3.869 | 4.098 |
| Mean per-request decode tokens/s | 3.495 | 3.685 |
| Mean visible TTFT (s) | 15.646 | 14.062 |
| Mean completion (s) | 42.877 | 39.874 |
| Completion p95 (s) | 45.022 | 42.493 |
| Raw-only batch tokens/s | 4.401 | 4.723 |
| Special / generated tokens | 308 / 2688 | 352 / 2880 |

Raw warmup IDs matched the earlier direct-protocol reference. Recorded output
IDs and text matched the serial HTTP references, including in the relocated
run; streamed text also matched decoding of the emitted IDs. The server and
workers exited successfully, and monitored health checks passed. See the
[serial log](../../results/cpu7b_http_sustained_serial_20261213.txt) and
[relocated log](../../results/cpu7b_http_sustained_relocated_20261213.txt).

The observed 6.9% increase in generated throughput is limited by the fixed
run order, repeated tasks and small p95 sample. One raw output was a
placeholder followed by special tokens and newlines; an inspected ChatML
response mutated its input despite an instruction not to. Inspected ChatML
responses were truncated at the completion limit. Non-special tokens can
still be whitespace; neither rate measures useful code or establishes broad
coding quality. The existing production placement and defaults are unchanged.
