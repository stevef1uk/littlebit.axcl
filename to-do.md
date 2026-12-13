# to-do.md
Location: /home/stevef/dev/littlebit.axcl/to-do.md

## 7B target scaling (2026-12-11)

- A preliminary matched greedy check measured mean decode 2.337 tokens/s on
  one target Pi versus 2.252 on two, with identical output for three short
  requests. The binaries differ and there was no explicit warmup; see
  [validation](docs/cpu-only-fork/VALIDATION.md#initial-one-versus-two-target-scaling-check)
  for timings and limitations.
- The complete 7B CPU bundle was copied to rpi8c after owner approval; all
  340 file checksums matched. See the
  [transfer record](results/cpu7b_rpi8c_full_copy_20261211_2208.txt).
- Three- and four-target greedy tests now match the same single-Pi reference
  for all three short requests. Their mean decode rates were 2.197 and
  2.212 tokens/s, respectively, versus 2.337 and 2.252 for the earlier
  one- and two-target checks. This is a preliminary sequential comparison,
  not evidence of sustained throughput, speculative performance or 32B
  scaling; see [validation](docs/cpu-only-fork/VALIDATION.md#three--and-four-target-scaling-checks)
  for topology and limitations.
- Two simultaneous independent requests were tested using separate pipeline
  replicas on the same three wired Pis. Four short pair samples produced
  3.058–4.195 aggregate output tokens/s including prefill, versus
  2.079–2.084 serially with four threads; all outputs matched the reference.
  The current worker does not support independent caches in one process, so
  this does not demonstrate a shared-worker scheduler. See
  [validation](docs/cpu-only-fork/VALIDATION.md#two-concurrent-independent-requests).
- The experimental two-replica HTTP queue passed a short concurrency 1–4
  retest after the owner changed rpi8c's power arrangement. The original run
  stopped on undervoltage; no power error was reported during the retest.
  See
  [validation](docs/cpu-only-fork/VALIDATION.md#two-replica-service-retest-after-power-change).
- A 15.6-minute longer-prompt run completed 13 two-request batches and two
  queue bursts. A controlled target-worker failure revealed that `/health`
  can incorrectly report OK after a request fails; only a full temporary
  process restart was tested for recovery. rpi8c reached 78.5 C against the
  80 C stop threshold. Improve failure detection and recovery, investigate
  thermal margin, and validate longer-term stability; see
  [validation](docs/cpu-only-fork/VALIDATION.md#sustained-two-replica-workload-and-worker-failure).
- Local queue changes quarantine a replica after a generation error, route new
  work away from it and fail queued work without replaying partial responses.
  Focused simulated tests cover these cases. Worker loss before a request can
  still be missed, and remote worker supervision, automatic recovery and
  physical validation remain open. The opt-in native CPU-draft prefill
  pipeline has now passed local parity tests and a short physical comparison;
  longer-context and sustained validation remain open. See
  [validation](docs/cpu-only-fork/VALIDATION.md#native-cpu-draft-prefill-pipelining).
- The previous two-replica prefill comparison was interrupted
  with an unexpected rpi5d reboot and rpi5b unreachable. No reboot command
  was issued; rpi5b test-worker cleanup could not be verified before its
  subsequent reboot. The cause remains unknown; see
  [validation](docs/cpu-only-fork/VALIDATION.md#two-replica-prefill-comparison-interrupted).
- rpi4-4 now has the CPU sources, checksum-verified 7B target and 0.5B draft,
  isolated service environment and prefill-capable ARM binaries. rpi5b is
  reachable again; see the
  [deployment record](docs/cpu-only-fork/VALIDATION.md#replacement-node-cpu-deployment).
- A short monitored two-replica comparison on the reconfigured wired cluster
  completed without a reboot; chunk 16 improved prefill and both modes matched
  reference text. The prior rpi5d reboot is unexplained, and sustained testing
  and worker recovery remain open; see
  [validation](docs/cpu-only-fork/VALIDATION.md#two-replica-prefill-comparison-on-four-wired-pi-5s).
- A 32-minute monitored sweep compared chunks 8, 16, 32 and 64 with ten
  measured two-request batches each. Chunk 16 remains the known-good baseline;
  chunk 8 was close, while 32 and 64 had longer TTFT. Worker synchronization
  time was not isolated; see
  [validation](docs/cpu-only-fork/VALIDATION.md#four-pi-prefill-chunk-sweep).
- An isolated CPU-draft overlap prototype on one replica reduced mean prefill
  from 15.166 to 14.484 seconds and from 16.078 to 15.183 seconds on two
  prompts, with all recorded token IDs matching. These are two samples per
  mode and prompt, not a two-replica service result; the target and draft
  each slowed while overlapping. Keep the current service default and
  investigate concurrency and contention before integrating it; see
  [validation](docs/cpu-only-fork/VALIDATION.md#cpu-draft-prefill-overlap-on-one-wired-replica).
- A four-configuration, two-replica direct-protocol test found 4.492
  combined tokens/s for serial local drafts, 4.466 for overlapping local
  drafts, 4.830 for overlap with drafts on rpi5d/rpi5b, and 4.423 with
  pinned local drafts. All output token IDs matched. The relocated result is
  promising but is not a native HTTP result; memory bandwidth remains
  unmeasured. Keep the existing default and validate relocation and
  continuous streaming in the service before adopting changes; see
  [validation](docs/cpu-only-fork/VALIDATION.md#two-replica-cpu-draft-overlap-and-placement).
- A ten-minute-per-configuration streaming HTTP comparison measured 4.369
  combined generated tokens/s with serial local drafts versus 4.669 with
  relocated overlapping drafts. Output IDs matched references, but repeated
  prompts, special tokens and truncated or unhelpful responses limit the
  result; the production default remains unchanged. See
  [validation](docs/cpu-only-fork/VALIDATION.md#sustained-streaming-http-comparison).

## 32B preparation (2026-12-11)

- The 32B checkpoint download is complete. Header/shape validation covers all
  14 shards and 771 expected tensors, not content checksums.
- The CPU exporter supports `--model-config 32b`; its full dry run estimates
  20.07 GiB. One real K projection was quantized and three blocks checked.
  The existing 7B dry run and focused exporter tests passed.
- An isolated CPU-only OMEN build passed 7/7 selected CTest cases. One real
  32B layer was exported in the session workspace; on OMEN, synthetic hidden
  states produced zero-difference batched/sequential outputs and rollback replay.
  Separate CPU-only builds on rpi8c and rpi58 each passed 7/7 CTest cases;
  compatible workers were checksum-verified on rpi5d and rpi5b. These copied
  workers have not been tested with 32B weights.
- A monitored full export stopped during layer 17 when system-wide swap use
  rose by 295 MiB from its baseline, exceeding the 256 MiB safety limit.
  The partial 5.1 GiB bundle is incomplete and must not be used as a model.
  Post-stop inspection found roughly 0.63 GiB free, 20.6 GiB cached and
  2.97 GiB swap used, but did not identify the cause of the swap increase.
  The partial bundle and [export log](results/qwen32b_full_export_20261211_1917.txt)
  are preserved.
  At that point, full export and model validation remained open.
- After OpenCode and Chrome were closed, a second monitored export stopped
  during layer 12: system-wide swap use was 336.5 MiB above its baseline,
  exceeding the same 256 MiB limit. Its separate partial bundle and
  [retry log](results/qwen32b_full_export_20261211_1930.txt) are retained;
  two VS Code processes together increased swap use by about 365 MiB between
  pre-retry and post-retry snapshots, but the cause is unconfirmed.
  the snapshots do not establish the cause.
- A third monitored export completed in
  `models/cpu_qwen32b_full_cpu_20261211_1933`. All 771 manifest entries and
  file sizes were checked, totaling 21,551,730,688 bytes. The retry monitored
  memory pressure, free swap, OOM events, temperature and disk space rather
  than stopping solely on swap growth. The
  [export log](results/qwen32b_full_export_20261211_1933.txt) records host
  conditions. Four-Pi deployment and full reference parity, residency and
  model quality remain unverified.
- A hypothetical 16/16/14/18 split on rpi8c/rpi5b/rpi58/rpi5d with
  2048-position FP32 KV caches estimates 6.24/4.79/4.19/5.84 GiB for
  fully resident weights plus KV, respectively. This excludes OS, runtime,
  workspaces and draft; fit and paging remain unmeasured.
- The rpi5b, rpi58 and rpi5d shards were transferred over Ethernet and
  SHA-256 verified. Deployment was stopped at the user's request when the
  rpi8c Wi-Fi transfer began; the rpi8c directory is incomplete. rpi8c eth0
  reports no carrier. No four-Pi inference test was started. See the
  [deployment log](results/qwen32b_deploy_20261211_1941.txt).
- A preliminary 32B greedy test used OMEN for layers 0:16 and the three
  wired Pi 5s for the remaining layers, without a draft. Two runs of one
  17-token prompt produced the same 16 output tokens with batch-4 and
  token-at-a-time prefill; decode measured 0.500 and 0.503 tokens/s.
  This is internal consistency, not independent reference parity or a
  four-Pi result. The [test log](results/qwen32b_wired_test_20261211_1940.txt)
  records timings, health and clean shutdown. Pi swap usage increased during
  the test, so paging-free residency remains unverified.
- With the 0.5B draft on the NPU Pi and the same wired OMEN/three-Pi target,
  two short prompts each matched greedy output across two greedy and two
  speculative runs. Decode was 0.501/0.505 versus 0.705/0.690 tokens/s
  on the first prompt and 0.465/0.465 versus 0.765/0.746 tokens/s on the
  second. All workers exited successfully and NPU CMM returned to 18 MiB.
  See [validation](docs/cpu-only-fork/VALIDATION.md#32b-npu-draft-experiments)
  for request timings, acceptance, profiling and limitations. These are not
  sustained throughput or independent model-quality measurements.
- Next, broaden correctness and performance checks across longer prompts and
  rejection cases before integrating this experimental draft path by default.
  Prioritize the wired Pi 5 topology and avoid bulk Wi-Fi transfers; four-Pi
  residency and the forthcoming Pi 5 configuration remain unverified.
- A 57-token coding prompt took 58.136 seconds to prefill and 78.175 seconds
  to generate 40 greedy tokens (0.499 tokens/s). The output was truncated
  in its docstring. The comparison was deliberately interrupted during the
  first speculative run because this latency is impractical; no matched
  longer-prompt speculative result or complete code answer was obtained.
  Experimental processes stopped and NPU CMM returned to 18 MiB; see the
  [log](results/qwen32b_long_compare_20261211_2011.txt).
- A prefill-only probe on the same prompt and existing wired workers measured
  58.109 seconds serial versus 33.785 seconds with two chunks in flight,
  using 16-token chunks. The first token matched, and all workers exited.
  This single ordered sample does not establish full-generation parity or a
  decode speedup; see the
  [log](results/qwen32b_prefill_probe_20261211_2021.txt).
- A provisional four-Pi-5 target split is layers 0:14/14:31/31:48/48:64,
  with embeddings on the first Pi and the head on the last. Actual exported
  file sizes plus 2048-token FP32 KV give 5779/5214/5214/5371 MiB,
  respectively, assuming every weight file is resident. This excludes OS,
  runtime and workspaces, and is not a measurement of fit or paging. Check
  the arriving Pi's memory and wired link before planning deployment.
- The wired Pi 4 is reachable as `pi@192.168.10.4`, with approximately
  2.9 GiB available memory at inspection. Its old A72 worker rejects
  `--model-config`; a separate current CPU-only A72 build passed 6/6 CTest
  cases and was used for the one-layer experiment below. This does not
  establish that a full 32B shard fits in its 4 GB RAM.
- A short rpi5d-to-rpi58 link test measured 2.34 Gb/s receiver throughput
  and 0.234 ms mean ICMP RTT; it also reported 474 TCP retransmissions.
  Collective latency and the cause of the retransmissions remain unverified.
- A separate 128-exchange, 20 KiB wired TCP echo probe measured 0.394 ms
  median round-trip and 53.385 ms total. This is not a collective benchmark
  or a tensor-parallel throughput result; see the
  [log](results/qwen32b_wired_rtt_20261211_2024.txt).
- A four-rank synthetic FP32 star all-reduce using OMEN and the three wired
  Pi 5s passed result checks on all ranks. For 128 operations, root-side
  measurements totaled 120.025 ms at one-token and 424.758 ms at four-token
  vector sizes. This idle-network Python probe is not 32B inference and does
  not establish throughput on four Pis. See the
  [log](results/qwen32b_collective_probe_20261211_2025.txt).
- A real layer-32 tensor-parallel probe found that distributed attention
  projection failed its original tolerance on batch-four inputs, including
  with all ARM workers. Gathering attention and computing the full output
  projection on one worker passed the same gate for eight synthetic steps
  on four ARM processes across three Pis (two on rpi58), but failed with
  mixed OMEN/Pi workers. This is not a full-model or four-Pi throughput
  result; the projection is serialized. See
  [validation](docs/cpu-only-fork/VALIDATION.md#32b-tensor-parallel-real-layer-probe)
  for cross-architecture controls, measurements, cleanup and limitations.
- Next, investigate numerical propagation over multiple layers and real
  prompts, and measure the centralized projection's cost on four physical
  wired Pi 5s when available. Do not treat this one-layer tolerance result
  as token or model-quality parity; the mixed-architecture failure remains
  unresolved.
- A new Cortex-A72 Pi 4 build and checksum-verified layer shard enabled a
  four-physical-Pi experiment (Pi 4 plus three Pi 5s). The centralized
  projection passed all eight one-layer synthetic steps against the Pi 5
  reference. Single-position timings in a non-diagnostic sample were
  41.4–48.7 ms versus 26.9–29.4 ms for the preceding standalone reference;
  timings have different measurement boundaries, not a full-model benchmark.
  See [validation](docs/cpu-only-fork/VALIDATION.md#32b-tensor-parallel-real-layer-probe).
- Replacing the Pi 4 with rpi8c over Wi-Fi also passed the one-layer gate.
  Inspection found OpenMP defaulted to one thread on rpi8c and rpi5d, but
  the tested A76 batch kernel explicitly requests four and overrides that
  default; the earlier inference that these workers used one was wrong.
  With four threads explicitly configured, six single-position samples averaged 32.27 ms
  with rpi8c versus 42.65 ms with the Pi 4 in sequential runs. This is
  one layer, not a full-model throughput result; CPU and network effects
  are not isolated. See
  [validation](docs/cpu-only-fork/VALIDATION.md#32b-tensor-parallel-real-layer-probe).
- Replacing rpi8c with OMEN yielded 12.405 ms mean for six one-layer
  single-position steps, but failed both batch-four accuracy checks. The
  existing OMEN matrix kernel was built without OpenMP, so this is not an
  optimized OMEN upper bound or full-model result. See the
  [log](results/qwen32b_tp_omen_standin_omp4_20261211_2125.txt).
- The existing Pi 5 cluster kernel was measured on the full real 32B
  layer 32 with enforced OpenMP limits. Across 48 short single-position
  samples each, one thread had a 48.779 ms median and four had 27.431 ms.
  This uses the project's block-32 INT4 format, not Q4_K_M; warm one-layer
  measurements cannot establish full-model throughput or paging behavior.
  See [validation](docs/cpu-only-fork/VALIDATION.md#single-pi-32b-layer-benchmark).

> **Superseded: do not run the historical commands below.** They use the old
> rpi5c/rpi5b roles and the M63 model directory, not the current CPU-only design.
> Intended topology: rpi8c runs the CPU 0.5B draft and coordinator; rpi5d and
> rpi58 run the 7B target shards.

## Verified progress — CPU-only 7B (2026-12-11)

- The AXCL-disabled ARM build on rpi8c passed 6/6 CTest cases. The CPU binaries
  have no libaxcl dependency.
- The full BF16 checkpoint was exported to a new CPU INT4 bundle on rpi5d.
  The manifest and measured weight RMSE are recorded in
  [phase3_7b_cpu_runtime_20261211.txt](results/phase3_7b_cpu_runtime_20261211.txt).
- The single-process 7B CPU reference produced finite full-vocabulary logits and
  repeatable greedy token IDs.
- A two-stage target-only pipeline on one rpi5d matched the same CPU reference
  on three prompts. This is not the intended rpi5d/rpi58 distributed topology.
- Short single-node decode measurements found no robust gain beyond two threads;
  no sustained or multi-Pi speedup is claimed.
- The approved native CPU-only rpi58 build passed 6/6 CTest cases. The
  rpi5d/rpi58 target-only path and rpi8c speculative path each matched a
  single-node 7B CPU reference on five short requests, including a repeated
  request and a context-16 boundary.
- Three additional requests, each producing 24 tokens at context 64, matched
  their CPU reference for greedy at two and three target threads and for
  speculation at two threads. The same prompt was repeated twice.
- On the longer requests, greedy decode with the two-thread setting was 2.244-2.267 tokens/s;
  speculation ranged from 2.060 to 2.534 tokens/s. It helped the repeated
  prompt and hurt the other. The original NEON kernel did not enforce the
  configured OpenMP thread count, so these runs cannot establish a two-versus-
  three-thread comparison. These short samples do not establish a general speedup.
- A default-off CPU batch prototype passed native tests and bounded network
  parity checks. With explicit four-thread target OpenMP settings, speculative
  decode measured 2.922-3.585 tokens/s versus 2.081-2.498 for the matched
  original implementation on two distinct 24-token prompts (one repeated).
  Greedy decode remained approximately 2.2 tokens/s. See
  [VALIDATION.md](docs/cpu-only-fork/VALIDATION.md#experimental-cpu-batch-prototype)
  for individual results, limitations and the two-thread comparison.
- Two longer coding prompts (153 and 162 tokens, 48-token outputs) matched
  their CPU references in both modes. Prototype speculative decode reached
  3.893 and 3.736 tokens/s versus 2.135 and 2.141 greedy; total time was
  dominated by target prefill. The first generated answer violated the
  prompt's no-mutation instruction despite token parity. Details and a
  debugger-instrumented attention sample are in
  [VALIDATION.md](docs/cpu-only-fork/VALIDATION.md#longer-coding-prompt-profile).
- An isolated greedy prefill pipeline using existing binaries reduced target
  prefill from 22.835/24.068 s to 14.066/14.715 s on those two prompts with
  32-token chunks. Eight output tokens per prompt matched the reference.
  Subsequent experimental speculative integration is noted below; see
  [VALIDATION.md](docs/cpu-only-fork/VALIDATION.md#isolated-prefill-pipelining-experiment).
- The existing M63 AX8850 7B target with CPU 0.5B draft processed the same
  prompts at 8.527/7.669 reported decode tokens/s; this is not the requested
  NPU draft and is not token-identical to the CPU target. The compiled 0.5B
  NPU models have since been downloaded, verified and tested with the 7B CPU
  target. A subsequent native NPU-draft comparison matched both 48-token
  references, with faster draft prefill but slower decode than the CPU draft
  on these two samples. See
  [VALIDATION.md](docs/cpu-only-fork/VALIDATION.md#ax8850-comparison-and-npu-draft-availability).
- An opt-in speculative coordinator now overlaps target prefill chunks and
  NPU draft prefill. All four modes matched 48 reference tokens on both coding
  prompts. Combined prefill took 14.267/14.963 s versus 24.155/25.696 s for
  the matched baseline. Fresh rpi8c/rpi58 builds each passed 7/7 CTest cases,
  and a live opt-in API request succeeded. See
  [VALIDATION.md](docs/cpu-only-fork/VALIDATION.md#experimental-pipelined-and-concurrent-speculative-prefill).
- All test workers stopped. rpi8c CMM returned to 18 MiB idle. Raw results and
  limitations are listed in [VALIDATION.md](docs/cpu-only-fork/VALIDATION.md).

## Current next steps — CPU-only 7B

1. Extend the paired native-draft comparison across more prompts and contexts;
   investigate NPU/CPU draft acceptance differences and prefill/decode tradeoffs.
   The 27B target at 10 tokens/s across the NPU Pi and four other Pi 5s remains
   unverified.
2. Extend speculative correctness coverage to each rejection position, full
   acceptance, EOS, invalid draft IDs, disconnects and longer contexts; the
   bounded network passes do not establish those cases.
3. Broaden the opt-in speculative prefill experiment to more prompts, chunk
   sizes, longer contexts and disconnect/failure handling. Treat gains beyond
   the two matched samples as unverified.
4. Keep the prototype default-off pending broader correctness and performance
   validation. Its measured speculative speedup is bounded and prompt-dependent.
5. Further compiler jobs require approval. Keep evidence in new files and
   preserve existing deployments.
6. Widths 1-3 and splits 14/14, 15/13 and 16/12 matched both coding references
   in bounded comparisons. Width 3 was fastest in the tested samples; split
   differences were small or inconsistent. Repeat across more workloads before
   changing defaults.
7. The optional draft cache-advance overlap passed simulated rollback/failure
   tests and two samples per prompt; no general speedup is established.
8. The first hand-written A76 batch-four INT4 kernel matched C++ exactly on
   tested inputs but showed no speedup in 21 paired samples per MLP shape.
   Further assembly approaches and full-runtime parity remain unverified.
9. NPU target-layer offload needs a distributed adapter, conversion, KV
   rollback and hybrid-reference validation. Wired coordinator control needs
   a topology change because rpi8c currently has no active Ethernet link.

The CPU profiling investigation found a potentially avoidable partial-batch
cost and identified an existing M60 batch-four kernel as prior art. See
[VALIDATION.md](docs/cpu-only-fork/VALIDATION.md#cpu-profiling-investigation)
for measured timings, limitations and the required correctness gates.

The earlier 0.5B CPU parity and 3-/4-Pi distributed gates were reported as passed.
They are valid for their recorded 0.5B configurations, but do not validate the 7B CPU
path or this corrected topology. Prior 3-Pi measurements did not show a single-request
speedup.

## Historical reported status (2026-12-11; not a current deployment report)

- **0.5 B INT4 draft** on rpi5c: built and running via `./build/littlebit-worker ...` (scalar flag).
- **7 B target** model `m63_7b_28l_m6_ctx8192` copied to rpi5d and rpi58.
- **Speculative decoding pipeline**: draft on rpi5c, targets on rpi5d/rpi58, coordinator on rpi5b.
- **CMake change**: `littlebit-worker` target added to `CMakeLists.txt` and committed to `distributed_cpu` branch.
- **Results**: `results/phase2_7b_speculative_20261211.txt` created and committed.

## Historical next steps — superseded
- Launch the draft on rpi5c (already done).
- Launch target workers on rpi5d and rpi58.
- Launch coordinator on rpi5b.
- Capture results and commit.

## Notes
- The repo now includes a `littlebit-worker` target in `CMakeLists.txt` for reproducible builds on aarch64 Pis.
- Pre-built binary available from rpi5b for immediate use.

## Historical built artefacts
- **CMakeLists.txt** updated with `littlebit-worker` target (commit `9eb372b` on `distributed_cpu`).
- **Pre-built `littlebit-worker` binary** from rpi5b (`~/dev/littlebit.axcl/build-dist/littlebit-worker`) that runs on any aarch64 Pi.
- **0.5 B INT4 model** (`cpu_draft_05b_int4`) present on rpi5c (`~/dev/littlebit.axcl/models/cpu_draft_05b_int4`).
- **7 B model** (`m63_7b_28l_m6_ctx8192`) copied to rpi5d and rpi58 (`/home/stevef/dev/littlebit.axcl/models/7b_original`).

## Historical, invalid commands — do not run
- The old speculative pipeline described here does not match the corrected CPU-only
  topology or the available model format.
- The following commands are retained only as historical context:
  - Draft on rpi5c: `ssh stevef@192.168.1.60 'cd ~/dev/littlebit.axcl && timeout 240 ./build-dist/littlebit-worker --model-dir models/cpu_draft_05b_int4 --layers 0:24 --embed --listen 0.0.0.0:17800 --next 192.168.10.6:17803 --threads 2 --max-pos 256 --name draft >/tmp/draft-c.log 2>&1 &'`
  - Target‑0 on rpi5d: `ssh pi@192.168.10.6 'cd ~/dev/littlebit.axcl && timeout 240 ./build-dist/littlebit-worker --model-dir models/m63_7b_28l_m6_ctx8192 --layers 0:13 --listen 0.0.0.0:17802 --data-listen 0.0.0.0:17803 --next 192.168.10.3:17805 --threads 2 --max-pos 256 --name t0 >/tmp/t0-d.log 2>&1 &'`
  - Target‑1 on rpi58: `ssh pi@192.168.10.3 'cd ~/dev/littlebit.axcl && timeout 240 ./build-dist/littlebit-worker --model-dir models/m63_7b_28l_m6_ctx8192 --layers 14:28 --head --listen 0.0.0.0:17804 --data-listen 0.0.0.0:17805 --next 192.168.10.6:17805 --threads 2 --max-pos 256 --name t1 >/tmp/t1-d.log 2>&1 &'`
  - Coordinator on rpi5b: `ssh pi@192.168.10.2 'cd ~/dev/littlebit.axcl && timeout 180 ./build-dist/littlebit-coordinator --workers 127.0.0.1:17800,192.168.10.6:17802,192.168.10.3:17804 --prompt "9707 1879 374" --gen 17 --max-pos 256 >/tmp/coord-7b.log 2>/tmp/coord-7b.err'`
- **Capture & commit results** (on OMEN):
  ```bash
  ssh pi@192.168.10.2 'cat /tmp/coord-7b.log' > results/phase2_7b_speculative_20261211.txt
  git add results/phase2_7b_speculative_20261211.txt models/7b_original
  git commit -m "7 B speculative decoding with 0.5 B draft on rpi5c"
  git push origin distributed_cpu
  ```

## Historical next steps after launch — do not run
- Monitor the coordinator log (`/tmp/coord-7b.log`).
- Verify CHUNK output matches the single‑node 7 B baseline (`littlebit-cpu --model-dir models/7b_original --gen 17 --max-pos 256 --threads 2`).
- If CHUNK lines match, speculative decoding is working; if not, investigate model compatibility or layer split.
- After successful runs, the results file and any log excerpts can be added to `results/` and committed as above.

---
**Status**: The historical speculative setup remains invalid. The corrected
three-node 7B setup passed the bounded tests above; broader correctness and
performance validation remain open.
