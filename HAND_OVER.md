# Handover: LittleBit.AXCL

Status as of 2026-12-13. This is a working handover, not a substitute for
checking the source, logs, current machine state and the owner's instructions.

## Project and guardrails

- OMEN's authoritative workspace is `~/dev/littlebit.axcl`. The current branch
  is `distributed_cpu`; the earlier four-Pi baseline commit was `c64a921`.
- Read [AGENTS.md](AGENTS.md) and [docs/DESIGN.md](docs/DESIGN.md). The tracked
  `docs/HANDOVER.md` and `docs/NEXT_TASK.md` are deleted in the current
  worktree; their HEAD versions are historical. Do not restore them without
  the owner deciding to do so.
- The worktree is heavily dirty, with valuable untracked source, experiments
  and logs. Inspect `git status`; do not reset, clean, overwrite benchmark
  evidence, or discard another person's changes. Keep existing paged runtimes.
  Some research sources and logs remain untracked and are not available in a
  fresh clone; preserve the OMEN worktree and inspect the actual Git status.
- Repository cleanup produced local commits that were not pushed as of this
  handover update. Check the branch and upstream before assuming a remote
  clone contains them. Local build trees, executables, HumanEval data and
  outputs, and recovered third-party system files are excluded from Git, not
  deleted.
- Ask before privileged commands, service changes, reboots, destructive
  operations, dependency upgrades, large downloads, GPU training/benchmarks,
  compiler jobs, Git pushes or publication. Do not modify the existing Python
  environment. Do not use `rsync --delete` or PCI remove/rescan; NVMe shares
  the PCIe switch. Stop tests on power, thermal, memory or I/O errors.
- Use new experiment and result filenames, explicit AXCL session cleanup and
  verify idle CMM after AXCL tests. Report measured results separately from
  estimates. The owner requested an update after each test run.
- Preserve attribution: independently authored code Apache-2.0; upstream
  Samsung LittleBit CC BY-NC 4.0; Qwen Apache-2.0. Vendor model redistribution
  terms remain unresolved. Do not publish weights or proprietary SDK
  components. Do not claim native binary arithmetic or a full sub-bit model.

## Current objective

The owner wants to try the four-Pi 7B CPU optimizations on
Qwen2.5-Coder-14B-Instruct and copy the necessary model data to rpi4-4. The
14B download was started by the owner; do not interrupt it or start a second
download. No 14B distributed CPU performance has yet been measured.

The separate 7B sustained HTTP comparison has finished. The owner has seen
the results below; the baseline, validation record and to-do now include them.

## Machines and networking

Recheck names, addresses, memory, power, link speeds, free disk and health
before deployment or load. The most recent CPU test used:

| Host | SSH endpoint | Role in relocated HTTP test |
| --- | --- | --- |
| rpi5d | `stevef@192.168.10.6` | Target layers 0:14 and one draft |
| rpi58 | `pi@192.168.10.3` | Target layers 14:28 |
| rpi4-4 | `pi@192.168.10.4` | Coordinator and target layers 0:14 |
| rpi5b | `pi@192.168.10.2` | Target layers 14:28 and one draft |

These are four 8 GB Raspberry Pi 5s; rpi4-4 is a host name, not a current
claim that the target is a Pi 4. rpi8c is a separate AX8850 host at
`stevef@192.168.1.60`. The owner said rpi5c, used for earlier 14B work, is
currently off.

At the last 7B test, all four wired links reported 2.5 Gb/s Ethernet over
5 Gb/s USB and no current throttle flags. rpi5b had six pre-existing TX drops
that did not increase. OMEN's internet route was Wi-Fi (`wlp4s0`); the
192.168.10.x cluster route used a separate USB Ethernet adapter. These are
observations, not guarantees of current state.

## 7B CPU results

The known-good service baseline remains chunk-16 prefill, two independent
7B INT4 target replicas (14/14 layers each), CPU 0.5B speculative drafts,
512-token context and two simultaneous requests. Do not silently change the
service default or draft placement.

The corrected-network chunk-16 direct retest measured **4.452 combined output
tokens/s**, including prefill, and **3.448 decode tokens/s per request**.
See [four-Pi baseline](docs/four-pi-baseline.md).

The separate direct-protocol placement study measured 4.492 combined tok/s
for serial local drafts, 4.466 for overlapping local drafts, 4.830 for
overlap with drafts on rpi5d/rpi5b, and 4.423 for pinned local drafts.
All recorded outputs matched token IDs. It did not measure DRAM bandwidth;
fixed order and small sample size limit conclusions. See the baseline
document for conditions and logs.

### Ten-minute streaming HTTP comparison

An isolated experimental Python coordinator used the existing HTTP server
and replica pool; it was **not the native production coordinator**. Both
configurations used chunk 16, context 512, 96-token limits, two simultaneous
requests and alternating raw/ChatML versions of the same two coding tasks.

| Metric | Serial, drafts on rpi4-4 | Overlap, drafts on rpi5d/rpi5b |
| --- | ---: | ---: |
| Measured duration | 615.202 s | 616.884 s |
| Measured batches / requests | 14 / 28 | 15 / 30 |
| Combined generated tok/s, including prefill | 4.369 | 4.669 |
| Combined non-special tok/s | 3.869 | 4.098 |
| Mean decode tok/s per request | 3.495 | 3.685 |
| Mean visible TTFT | 15.646 s | 14.062 s |
| Mean completion | 42.877 s | 39.874 s |
| Completion p95 | 45.022 s | 42.493 s |
| Raw-only batch tok/s | 4.401 | 4.723 |
| Special / total generated tokens | 308 / 2688 | 352 / 2880 |

The observed aggregate improvement is about 6.9%, not a reproduction of
4.830 tok/s. Output token IDs and text were checked against references;
workers and server exited successfully and health guards passed. The two
tasks were repeated in fixed run order, p95 samples are small, and some
outputs were truncated or unhelpful. One raw output was a placeholder followed
by many special tokens/newlines; a ChatML interval-merging output mutated its
input despite an instruction not to. Non-special tokens can include
whitespace. These numbers do not establish useful-code throughput, broad
coding quality or production reliability.

Evidence and experiment source:

- [Serial HTTP log](results/cpu7b_http_sustained_serial_20261213.txt) and
  [relocated HTTP log](results/cpu7b_http_sustained_relocated_20261213.txt).
- [Guarded HTTP probe](results/cpu7b_http_sustained_probe_20261213.py),
  [experimental coordinator](results/cpu7b_http_overlap_20261213.py), and
  [focused streaming tests](tests/integration/test_cpu7b_http_overlap_20261213.py).
  Three focused tests passed previously.
- The [baseline](docs/four-pi-baseline.md),
  [validation record](docs/cpu-only-fork/VALIDATION.md), and
  [to-do list](to-do.md) include these results and caveats. Do not overwrite
  the raw logs.

For comparison, a single Pi CPU-only 7B greedy test averaged **2.337 decode
tok/s** over three short requests, without a draft. It was not a sustained
HTTP test and is not directly comparable to combined cluster throughput.
The [single-Pi validation](docs/cpu-only-fork/VALIDATION.md#initial-one-versus-two-target-scaling-check)
records its limitations. A separate Pi plus AX8850 conventional 7B smoke
test measured 3.721 decode tok/s; see the
[NPU baseline](CONVENTIONAL_7B_BASELINE_REPORT.md).

## 14B download and preparation

The owner approved and personally started the official BF16 checkpoint
download using the existing `hf` CLI, pinned to revision
`aedcc2d42b622764e023cf882b6652e646b95671`, into
`models/qwen2.5-coder-14b-instruct-bf16-20261213`. The six safetensor shards
total approximately 29.54 GB / 27.51 GiB. At the last read-only inspection
the downloader process existed, about 2.9 GiB was in its partial cache and
about 66 GiB was free on OMEN; completion and checksum verification were not
established. Check the owner's terminal or current state before proceeding.
Rerunning the same pinned `hf download` command can resume an interrupted
download, but avoid competing with an active download.

The earlier tracked handover referred to `checkpoints/Qwen2.5-Coder-14B-Instruct`
on OMEN, but that directory is currently absent. Searches found no other full
14B checkpoint in the inspected locations; that does not prove one cannot
exist elsewhere. The historical AX8850 deployment and partial CPU tail are
not a full CPU 14B bundle.

Preliminary work-in-progress changes add 14B geometry and dispatch to
[model.h](backends/arm_cpu/model.h) and
[model.cpp](backends/arm_cpu/model.cpp), and 14B support to the
[CPU INT4 exporter](tools/export_qwen7b_cpu_int4.py). Four focused Python
exporter tests passed; the added C++ test and backend changes **have not been
compiled or run**. Obtain approval before compiler jobs.

The verified 14B geometry is 48 layers, hidden 5120, intermediate 13824,
40 query heads, 8 KV heads, head dimension 128 and vocabulary 152064.
From exporter geometry only, the estimated full CPU bundle is 9.597 GiB:
layers 0:24 plus embeddings 5.297 GiB, and layers 24:48 plus head 4.300
GiB. Actual size, Pi memory residency, paging and throughput are unverified;
these estimates exclude runtime overhead and KV cache.

Next steps:

1. Confirm the owner's download completed; validate revision, configuration,
   indexed shard presence, safetensor headers/shapes and content checksums
   against trustworthy publisher metadata. Check free disk and memory.
2. With the necessary approval, compile and run the focused backend tests.
   Export to a new uniquely named CPU bundle; preserve partial or previous
   artifacts. The exporter uses this project's block-32 INT4 format.
3. Adapt a separate experiment for the 48-layer model: existing 7B probe
   commands hard-code the 7B model and 14/14 split. Verify a feasible
   partition and draft placement, copy needed shards to rpi4-4 and the other
   required Pis using approved SSH/rsync, and verify checksums. Do not assume
   the complete model fits on a single 8 GB Pi.
4. Run guarded correctness and matched serial-versus-overlap measurements
   only when ready; track parity, useful output, prefill, TTFT, decode,
   completion latency, memory, temperature, throttling and network health.
   Report after each run. Do not claim a 14B speedup before measurement.

## 32B and other context

The [32B BF16 checkpoint](models/qwen2.5-coder-32b-instruct-bf16/) remains on
OMEN; all 14 shards named in its index were present at inspection, but this
was not a new content checksum verification. The complete CPU export is
`models/cpu_qwen32b_full_cpu_20261211_1933`; earlier `1917` and `1930`
exports are incomplete and preserved. Four-Pi residency remains unverified.
See [to-do.md](to-do.md) for prior 32B tests and constraints.

The separate 14B AX8850 persistent-KV runtime has an M59C host-cache
optimization recorded in the [M59C report](experiments/m59c/M59C_REPORT.md).
The two current runtime source hashes match the [M59D record](experiments/m59d/M59D_REPORT.md),
which reports earlier physical parity and cleanup checks. This is separate
from the unvalidated 14B distributed CPU preparation; no new AXCL test was
run during this repository cleanup.

The owner asked about OpenNN. Its public project offers a Qwen3 example, but
Qwen2.5-Coder INT4 and this four-Pi deployment were not established as
supported; no OpenNN comparison was run. Current OpenNN is AGPL-3.0 or
commercial. A matched llama.cpp single-Pi comparison was suggested, not
approved or performed.
