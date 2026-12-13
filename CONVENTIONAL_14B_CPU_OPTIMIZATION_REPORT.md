# Conventional 14B CPU INT4 Workspace Experiment

Date: 2026-12-02

## Result

The isolated workspace-reuse implementation is numerically exact but does
not produce a repeatable full-model speedup. It removes the per-matvec C++
`std::vector` allocations and reuses activation, scale, normalization and
output buffers, but the measured difference is within run-to-run variation.
The optimization should not replace the validated control.

The best current setting remains the original native INT4 path with two CPU
threads.

## Implementation

New experimental-only files:

- `runtime/cpu_matvec_int4_workspace.cpp`
- `runtime/cpu_head_int4_workspace.cpp`
- `runtime/cpu_transformer_int4_workspace.py`
- `runtime/cpu_head_int4_workspace.py`
- `benchmarks/run_conventional_cpu_workspace_experiment.py`

The original `runtime/cpu_matvec_int4.cpp`, `runtime/cpu_head_int4.cpp`,
`runtime/cpu_transformer_int4.py` and validated persistent-KV runtime were not
modified. The Pi-only experimental shared libraries were compiled from the
new sources; no model or dependency was changed.

The workspace path preserves the existing block-32 INT4 format, activation
quantization arithmetic, ARM dot-product kernel and output layout. A layer
and output-head probe produced exact array equality (`max_abs=0.0`) against
the control. The coding prompt produced identical token IDs:

`[73594, 12669, 198, 750, 912, 32964, 2877, 11]`.

## Matched full-model measurements

Prompt, model partition, context, generation limit and environment were
held constant. Each run used the existing 39-token prompt, 8 generated
tokens, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and a fresh model
load. The 1-thread run was a shorter four-token probe; 2- and 4-thread runs
used eight tokens.

| Threads | Variant | Decode ms/token | Decode tok/s | TTFT | CMM |
|---:|---|---:|---:|---:|---:|
| 1 | Control | 657.29 | 1.521 | 12.551 s | 6658 MiB |
| 1 | Workspace | 661.70 | 1.511 | 12.372 s | 6658 MiB |
| 2 | Control | 542.84 | 1.842 | 8.322 s | 6658 MiB |
| 2 | Workspace | 547.19 | 1.828 | 8.437 s | 6658 MiB |
| 4 | Control | 551.25 | 1.814 | 9.415 s | 6658 MiB |
| 4 | Workspace | 553.61 | 1.806 | 8.083 s | 6658 MiB |

A second decode-only 2-thread pair measured 547.21 ms/token control and
542.93 ms/token workspace. This reverses the sign of the small difference,
so it is not evidence of a stable improvement. The matched result range is
approximately 0.8% and is smaller than the observed run-to-run variation.

Host RAM stayed within the normal run range and CMM remained 6658 MiB for
all full-model runs. `vcgencmd get_throttled` remained `0x0`; no thermal or
I/O error was reported. The AXCL `/tmp/axcl/axcl_logs.txt` permission
warning remained nonfatal.

## CPU timing instrumentation

The workspace variant resets its phase counters after prefill, so these
values cover decode-only CPU work. At two threads, the second decode-only
pair measured:

| Phase | Control | Workspace |
|---|---:|---:|
| Six CPU layer steps | 645.75 ms aggregate | 638.10 ms aggregate |
| CPU attention | not exposed by control path | 169.92 ms aggregate |
| CPU MLP | not exposed by control path | 467.03 ms aggregate |
| Output head | 265.26 ms aggregate | 266.82 ms aggregate |

These are aggregate timings over the generated decode calls, not per-token
values; the workspace values divide by the number of decode calls for a
per-token estimate. The control implementation has no internal attention/MLP
phase hooks, so its CPU attention/MLP split is not claimed independently.
The aggregate CPU timings are nested and must not be added to full-model wall
time without accounting for the surrounding generation loop.

The isolated native kernel and workspace kernel both retain the same seven
projection sequence per CPU layer. Workspace reuse therefore removes
allocation churn but does not reduce INT4 arithmetic, memory reads, attention
einsums or output-head work. This explains the lack of a material gain.

## Assessment

| Opportunity | Measured/estimated saving | Effort | Risk | Decision |
|---|---:|---:|---|---|
| Reuse INT4 activation/scale/output workspaces | 0 to approximately 4 ms/token, not repeatable here | Medium | Low numerical risk; added experimental code | **Reject as primary optimization** |
| Tune CPU threads | Two threads beat four in the matched 8-token run: 1.842 vs 1.814 tok/s control | Low | Thermal/contention sensitivity | Keep two-thread default |
| Optimize CPU attention/einsums | Unmeasured; workspace split shows approximately 21.2 ms/token attention aggregate in this short run | Medium | Numerical and cache-layout changes | Candidate after NPU/IO work |
| Optimize output head | Approximately 33 ms/token in the 2-thread decode-only pair | Medium/high | Logit equivalence and large weight bandwidth | Candidate, but not enough for 3 tok/s alone |
| Direct hidden-state device chaining | Potentially removes the existing host hidden-state transfer path | High | Private AXCL buffer ownership/lifetime | Investigate separately; do not implement here |
| Direct K/V output placement | Potentially removes per-layer device K/V slot copies | High | Requires verified AXCL output binding/allocation API | Feasible in principle, unverified in Python |

## Direct device-buffer feasibility

**K/V output placement:** The current persistent runtime already obtains
engine input/output pointers and performs device-to-device copies into the
persistent K/V slots. A zero-copy design would need the engine's K/V output
buffer to be bound directly to the persistent cache allocation, or an AXCL
buffer alias/export operation. No public binding operation for that ownership
transfer was found in the current Python path. The current D2D copy is
therefore the verified safe mechanism; direct placement is technically
plausible but unverified and should remain a separate experiment.

**Hidden-state sharing:** Each complete AXModel session currently returns a
host-visible output, which is then uploaded as the next layer's input. The
runtime does not expose a common device buffer binding between independent
sessions. The vendor AX-LLM source demonstrates a C++ IO-sharing technique
for its own complete-layer ABI, but that is not a drop-in Python interface.
A controlled AXCL D2D hidden-state chain or shared-IO binding experiment is
technically feasible without model recompilation, but it requires private
API validation and exact numerical regression. It was not implemented here.

## Performance ceiling and next decision

The measured conventional baseline remains approximately **1.84 tok/s** at
two CPU threads, consistent with the accepted 1.838 tok/s result. CPU
workspace reuse alone cannot reach 3 tok/s. Reaching 3 tok/s requires
removing at least approximately 211 ms/token from the 544 ms baseline;
5 tok/s requires approximately 344 ms/token. The largest credible next
targets remain NPU execution/IO, hidden-state transfer elimination and
possibly output-head bandwidth, not allocator reuse.

The shortest next experiment is an isolated hidden-state device-buffer
sharing prototype with the existing persistent-KV model and exact token
comparison. Do not change the partition or migrate runtimes based on this
negative CPU workspace result.

## Evidence

- `benchmarks/conventional_cpu_control_t1_probe.json`
- `benchmarks/conventional_cpu_workspace_t1_probe.json`
- `benchmarks/conventional_cpu_control_t2_20261202.json`
- `benchmarks/conventional_cpu_workspace_t2_20261202.json`
- `benchmarks/conventional_cpu_control_t4_20261202.json`
- `benchmarks/conventional_cpu_workspace_t4_20261202.json`
- `benchmarks/conventional_cpu_control_t2_decodeonly_20261202.json`
- `benchmarks/conventional_cpu_workspace_t2_decodeonly_20261202.json`
- `runtime/qwen14b_hybrid_persistent_kv.py`
- `runtime/cpu_transformer_int4.py`
- `runtime/cpu_matvec_int4.cpp`
- `M23_VENDOR_RUNTIME_AUDIT.md`
