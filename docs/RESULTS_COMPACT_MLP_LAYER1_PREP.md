# Compact MLP layer-one physical deployment preparation

## Current status — standalone Objectives A–C complete

The supplied 256-row held-out reference is now validated on the Pi. Existing
layer-zero FP32-output factor AXModels reproduce layer-one V2/U1 arithmetic
using explicit host quantization, graph-grid mapping, and output rescaling.
The compact signed-INT4 G32 down projection runs through the existing ARM
INT4 kernel. The complete physical MLP matches the frozen compact reference
with 1.3030% relative L2 error and 0.999909 mean row cosine. Detailed
measurements, limitations, and artifact paths are recorded at the end of this
report; earlier preparation and synthetic-probe sections remain historical
evidence.

## AX8850 full-width control follow-up

The newly compiled full-width constant-S8 U control
(`compiled/objective_l_constant_s8_u_full_layer1/`) physically ran on the Pi
at 6.141 ms mean and 6.207 ms P95. The AXModel is 51,486,831 bytes; each call
uses 3,712 H2D bytes and 55,296 D2H bytes. This is a performance control only:
the random-input comparison had relative L2 0.259851 and cosine 0.968165 due
to coarse output quantization, so it is not a compact-reference validation.

For component comparison, existing runtime-packed full-width graphs measured
19.291 ms mean for V and 50.459 ms mean for U, while constant-S8 full V
measured 3.044 ms mean. The controls imply about 12.28 ms for two V passes
plus U before SwiGLU, down projection and host orchestration. This is an
extrapolated budget, not a complete compact-MLP result. The raw U benchmark
is preserved as `benchmarks/objective_l19_constant_s8_u_full_layer1.json`.

## Corrected packed-factor physical validation

The full-width constant-packed V and U graphs were corrected and validated
against the layer-one arithmetic. The correction uses the runtime's
transposed tile bit layout, a unit-valued LUT, and FP32 accumulator output;
the earlier +/-127/U8 graph is retained only as historical diagnostic
evidence.

The packed V AXModel is 2,470,842 bytes and measured 8.920 ms mean / 9.237 ms
P95 across 512 residual passes. Relative L2 was `6.28e-8`, with cosine
`1.000000`. The packed U AXModel is 6,636,935 bytes and measured 24.666 ms
mean / 25.061 ms P95 across 256 rows. Relative L2 was `1.88e-8`, with cosine
`1.000000`.

The corrected batch-two V graph measured 17.958 ms for two rows and both
residual passes, or 8.979 ms per row, with relative L2 `7.10e-8` and cosine
`1.0`. This demonstrates shared scheduling, not reduced physical weight
traffic.

The resulting packed two-branch component estimate is approximately 84.99 ms
before SwiGLU, down projection and orchestration. It is numerically valid but
does not approach the approximately 5.36 ms MLP budget required to match the
validated persistent-KV throughput.

## Initial preparation outcome (historical)

The transferred compact artifacts were inspected, checksum-verified against
their manifests, and extracted to a separate Pi staging directory:
`/home/stevef/littlebit_compact_staging_2b4f0be9`. No project files were
overwritten. A bounded exploratory test also executed the staged layer-one
gate/up weights through the existing layer-zero factor AXModels. No
layer-one-specific graph, down projection, complete MLP, or full-model
integration has been executed.

The archive contains 11 expected entries and no absolute or parent-traversal
paths. Its recorded archive SHA256 is
`2b4f0be93c55b59aa27fd5e993b4d8277b8cd81360e8504fc9bca26741709e14`.
The staged NPZ files were independently re-hashed and match their manifests:

| Layer | Packed payload | NPZ file bytes | SHA256 |
|---|---:|---:|---|
| 1 | 57,604,096 bytes (54.935547 MiB) | 57,607,602 | `f1851baca3195f891c37b649ff8c6942ff4afe4ea02d6bc9f986915d9c7d849e` |
| 2 | 57,604,096 bytes (54.935547 MiB) | 57,607,602 | `33d207ec559a15015265367fae271f2ba91d4fe1ae0001484d2acf697e36aa44` |

Using the existing Pi Python environment, all 14 arrays in each layer archive
were loaded and checked against manifest names, shapes, dtypes, byte counts,
and finiteness; total payload sizes matched and all down scales were positive.

The archive's `runtime/compact_mlp.py`, `training/export_compact_mlp.py`, and
`training/validate_compact_mlp.py` have the same SHA256 values as the existing
untracked project copies. Those files and all other pre-existing untracked
work were preserved.

## Recorded software-reference results

The archive's validation JSON, rather than a new run in this deployment
session, records for layer 1:

| Split | Rows | Compact/reference equivalence | Relative L2 vs BF16 teacher | Mean cosine vs teacher |
|---|---:|---|---:|---:|
| Validation | 4,096 | SwiGLU and MLP exact; max absolute difference 0 | 0.1322150 | 0.9916967 |
| Test | 4,096 | SwiGLU and MLP exact; max absolute difference 0 | 0.1587842 | 0.9920644 |

These are software-reference results recorded in the supplied artifact; they
are not Pi or AX8850 measurements. They separate the intended compression
error from any not-yet-measured physical execution error.

## Pi state and existing layer-zero implementation

The user moved the Pi back to direct mains power, bypassing its UPS. At the
latest idle check, `vcgencmd get_throttled` was `0x50000`: current
undervoltage/throttling bits were clear, while historical undervoltage and
throttling bits remain set since boot. The probe recorded a maximum CPU
temperature of 52.7 C and 46 C NPU temperature; active throttle bits stayed
clear. CMM returned to 18 MiB after cleanup, with 0% NPU utilization at the
post-run idle check.

The existing layer-zero AXModels are present on the Pi:

| Artifact | Size |
|---|---:|
| Gate V factor | 104,000 bytes |
| Gate U factor | 248,475 bytes |
| Up V factor | 104,000 bytes |
| Up U factor | 248,475 bytes |
| Dense down projection | 73,754,786 bytes |

`runtime/hybrid_mlp_v2.py` keeps packed gate/up weights resident using
`runtime/resident_tiled.py`, but copies each factor output to host memory
before the next operation. Host code performs scaling and SwiGLU. The down
AXModel is a static layer-zero model with its weights embedded, so it cannot
execute layer-one down weights as-is. The measured layer-zero result remains
68.860 ms mean MLP latency and 93 MiB incremental CMM; it is not a prediction
for layer one.

Layer-one binary factors have the same rank and matrix dimensions as the
existing tiled gate/up factors, and the manifest's LSB-first, zero-is-positive
encoding matches the existing tile-packing convention. The existing graphs'
input signatures were inspected: each V graph accepts 15 UINT8 packed tiles
and FP32 `[1,5120]`, returning FP32 `[1,3712]`; each U graph accepts 54 UINT8
packed tiles and FP32 `[1,3712]`, returning FP32 `[1,13824]`. The probe
successfully repacked and uploaded the layer-one factors to these buffers.

However, layer one specifies two-pass residual V activation quantization and
single-pass U quantization. The existing layer-zero graphs apply their own
fixed activation quantization, so using them unchanged did not reproduce the
compact arithmetic on the probe input. This is evidence against treating the
layer-zero runtime as already compatible, not a measure of the best achievable
layer-one physical error. A layer-one-specific graph/calibration or a
separately validated host-quantization path is needed. No native binary
arithmetic or native INT4 G32 execution has been established.

The compact MLP archive does not contain validation inputs or per-stage output
vectors. Its summary JSON cannot support physical numerical comparisons.
The existing layer-zero reference dataset is not a substitute for layer-one
inputs.

## Exploratory factor-reuse probe

`benchmarks/compact_mlp_layer1_factor_reuse_probe.py` was deployed as a
separate experiment and run once on a deterministic synthetic standard-normal
input (seed `20261201`). It used the staged layer-one weights and the existing
layer-zero factor AXModels, with exact compact arithmetic computed on the Pi
CPU as a reference. This is a compatibility smoke test only: one synthetic
row, old graph calibration, and no held-out activations or down projection.
Do not treat these metrics as layer-one acceptance or coding-quality evidence.

| Comparison | Gate branch | Up branch |
|---|---:|---:|
| V output vs compact-stage reference, relative L2 / cosine | 31.27% / 0.964921 | 29.30% / 0.968564 |
| U graph vs software on the same physical-derived U input, relative L2 / cosine | 6.19% / 0.998436 | 2.78% / 0.999676 |
| Complete gate/up branch vs compact reference, relative L2 / cosine | 37.24% / 0.961908 | 31.58% / 0.969249 |
| SwiGLU hidden vs compact reference, relative L2 / cosine | n/a | 51.88% / 0.945751 |

One-call H2D/engine/D2H timings were 0.362/9.179/0.251 ms (gate V),
0.350/24.525/0.344 ms (gate U), 0.365/9.211/0.218 ms (up V), and
0.344/21.407/0.322 ms (up U). These single observations are not mean or P95
latencies. AXCL-SMI observed 21 MiB CMM for a loaded V graph and 26 MiB for a
loaded U graph, versus 18 MiB idle; models were loaded and unloaded
sequentially, so simultaneous-residency CMM was not measured. Four sessions
were explicitly unloaded and CMM returned to 18 MiB. No active throttling or
increasing allocation was observed during this short probe.

Evidence was copied back and hash-checked:

- `benchmarks/compact_mlp_layer01_factor_reuse_probe_20261201_164141.json`
- `benchmarks/raw_compact_mlp_layer01_factor_reuse_probe_20261201_164138.log`

## Initial OMEN-side requirements (status updated below)

Before a defensible physical layer-one comparison, provide:

1. A fixed held-out layer-one test subset and metadata: sample indices, source
   split, input shape/dtype, and confirmation that TF32 is disabled. Start
   with at least 256 rows; retain the full 4,096-row subset for later
   acceptance.
2. One `layer01_reference.npz` (or equivalent named arrays) for those same
   rows: `input` `[N,5120]`, `gate` `[N,13824]`, `up` `[N,13824]`,
   `swiglu_hidden` `[N,13824]`, `compact_mlp_output` `[N,5120]`, and
   `teacher_mlp_output` `[N,5120]`, all FP32, plus sample indices and split
   metadata. These allow each projection, SwiGLU, complete MLP, and
   compression-versus-physical error to be measured without expanding the full
   model on the Pi.
3. Layer-one AX8850 models for gate-V, gate-U, up-V, up-U and down (individual
   `.axmodel` files or an explicitly documented fused alternative), with exact
   source ONNX, quantization configs, build logs, checksums, and
   input/output names, shapes, and dtypes. Gate/up models must expose the
   required packed-weight inputs and reproduce the specified residual-V and
   static-U arithmetic. The down model must use the supplied G32 weights or
   clearly document any conversion to a different physical weight format.
4. Physical artifact metadata sufficient to check compiled size, resident CMM,
   and whether intermediate tensors cross PCIe. The existing wrapper performs
   host/device copies between factor executions, so device-resident
   intermediates must not be assumed.

No executable layer-one `pulsar2 build` command can be specified yet: the
archive contains neither layer-one ONNX graphs nor layer-one quantization
configs, and its down weights are not present in the existing static down
AXModel. Reusing the layer-zero command/config without those inputs would be
speculative. No OMEN training, research-script modification, or Pulsar2
compilation was started.

## Initial validation gates (superseded below)

After the OMEN deliverables arrive, use a separate experimental runtime and
unique result files. First verify packed-weight round trips and graph buffer
bounds, then run layer-one gate, up, SwiGLU, and complete-MLP comparisons
against the frozen references. Measure error percentiles/cosine, AXModel size,
CMM, host RAM, transfer volume, mean/P95 latency, and CPU/NPU temperatures.
Only after standalone gates pass should layer one be considered for separate
full-model integration. Preserve the existing persistent-KV 14B baseline and
all layer-zero artifacts unchanged.

## Physical validation of layer one — 2026-12-01

The held-out reference `/home/stevef/layer01_reference.npz` was verified
against SHA256
`efceaab46cc142025959e9e9d8d8296e2b4917e81bdb7170bea3fd654d052045`.
It contains 256 deterministic rows with indices 0, 16, …, 4080; all
activation and output arrays are FP32, and the supplied metadata confirms
TF32 was disabled. The compact weight NPZ SHA256 remains
`f1851baca3195f891c37b649ff8c6942ff4afe4ea02d6bc9f986915d9c7d849e`.
The reference-set compact-versus-teacher result recomputed here is 12.0565%
relative L2 error with 0.992462 mean row cosine, consistent with the supplied
12.0566% / 0.992462 summary.

### Objective A — reuse of resident binary-factor AXModels

The existing graph calibration was read from
`models/swiglu_joint_v1/joint_calibration_results.json`. Gate V/U input
scales are `0.00118404` / `0.000928`; up V/U input scales are
`0.001084603915` / `0.000908461260`. The graph MatMuls use input zero points
0, weight scale `2/255`, and direct FP32 accumulator outputs (scale 1,
zero point 0).

For each layer-one V pass, host code computes the exact compact INT8
quantization codes, supplies `code * graph_input_scale` so the existing graph
quantizer reproduces those codes, and rescales its FP32 output by
`layer1_effective_scale / graph_input_scale`. The two V passes reuse the same
resident weights. U uses its calibrated static codes and the corresponding
graph-grid mapping/rescaling. This is quantized MatMul execution, not native
binary arithmetic; no AXModel or compiler rebuild was needed.

All 256 rows passed numerical comparison:

| Output | Relative L2 vs frozen reference | Mean row cosine | Maximum absolute error |
|---|---:|---:|---:|
| Gate branch | 0.00000678 | 0.99999999998 | 0.003182 |
| Up branch | 0.00002797 | 0.99999999952 | 0.001329 |
| SwiGLU hidden | 0.00023117 | 0.99999996446 | 0.002902 |

The small maximum errors occur at isolated outputs; average absolute errors
are `7.03e-6` gate, `1.54e-6` up, and `1.19e-7` SwiGLU. Gate/up V-stage
relative L2 errors were `1.34e-7` / `1.75e-7`; U graph execution versus the
software projection on the same input was `1.11e-7` / `1.24e-7`. This
demonstrates that explicit graph-grid mapping removes the large error seen in
the earlier synthetic probe.

The factor AXModels each retain their packed weights and are reused for every
row. The four loaded sessions raised CMM from the current 65 MiB idle baseline
to 87 MiB (+22 MiB), stayed at 87 MiB throughout the 256-row run, and returned
to 65 MiB after explicit unload. Mean H2D / engine / D2H times per graph call:

| Graph | H2D ms | Engine ms | D2H ms |
|---|---:|---:|---:|
| Gate V (two calls per row) | 0.310 | 8.566 | 0.221 |
| Gate U | 0.249 | 24.425 | 0.339 |
| Up V (two calls per row) | 0.274 | 8.553 | 0.218 |
| Up U | 0.249 | 20.567 | 0.334 |

Each V result is copied to host before the next pass/U call; intermediates are
not kept device-resident. From tensor shapes and FP32 dtypes, activation
traffic is 111,616 bytes H2D and 169,984 bytes D2H per complete MLP
(275 KiB total), or 68.75 MiB across 256 rows. The packed factor weights
account for approximately 16.77 MiB of one-time input uploads; this transfer
volume is calculated from buffer sizes, not independently measured by a PCIe
counter.

### Objective B — compact INT4 G32 down projection

The compact down weights use signed two's-complement INT4, adjacent even/odd
nibble packing, and FP16 group scales. The existing ARM kernel expects
offset-8 nibbles with the first 16 values in low nibbles and second 16 in high
nibbles, plus FP32 scales. The adapter recodes/reorders nibbles and widens
only the scales; it does not expand the matrix to FP32. An initial two-row
repack used the wrong nibble ordering and failed (97.67% relative L2,
0.3534 cosine); that run is preserved. Correcting the source-to-kernel layout
passed the decoded-weight check.

For all 256 held-out SwiGLU inputs, a streaming FP32-activation reference
matched the supplied compact output to `3.79e-7` relative L2 and
0.9999999999999 mean row cosine. The native kernel adds per-group INT8
activation quantization; versus that FP32-activation reference it measured
1.3027% relative L2, 0.999909 mean row cosine, `5.15e-4` mean absolute error,
and 0.06747 maximum absolute error. Mean / median / P95 kernel latency was
4.10 / 3.84 / 5.48 ms with two threads.

| Down-weight representation | Size |
|---|---:|
| Compact packed codes + FP16 scales | 39,813,120 bytes (37.97 MiB) |
| Native kernel blocks + FP32 scales | 44,236,800 bytes (42.19 MiB) |
| Additional repack storage | 4,423,680 bytes (4.22 MiB; 11.11%) |

This is a host-CPU implementation. There is no layer-one NPU down AXModel,
and no claim is made that the down weights execute on the NPU.

### Objective C — complete physical MLP

The full pipeline ran all 256 rows through four resident NPU factor graphs
(two V passes and one U call for each of gate/up), host SwiGLU, and the ARM
INT4 down kernel. FP32 down results on the physical hidden states separately
isolate factor execution from the kernel's additional activation
quantization.

| Comparison | Relative L2 | Mean row cosine | Mean absolute error | Max absolute error |
|---|---:|---:|---:|---:|
| FP32 down on physical hidden vs frozen compact MLP | 0.0001350 | 0.999999984 | 2.38e-6 | 0.000724 |
| INT4 kernel vs FP32 down on same hidden | 0.0130283 | 0.999909393 | 5.15e-4 | 0.067472 |
| Complete physical MLP vs frozen compact MLP | 0.0130303 | 0.999909375 | 5.15e-4 | 0.067470 |
| Frozen compact MLP vs BF16 teacher | 0.1205654 | 0.992461811 | 0.006510 | 1.43716 |
| Complete physical MLP vs BF16 teacher | 0.1215712 | 0.992391406 | 0.006550 | 1.47547 |

The physical execution adds about 0.101 percentage points of relative L2
error versus the BF16 teacher on this subset. Complete-MLP per-row latency was
88.06 ms mean, 88.34 ms median, and 90.54 ms P95; down-kernel latency within
that run was 4.43 ms mean and 5.86 ms P95. The P95 absolute output error
against the compact reference was 0.001545; P95 relative token error was
12.81% and maximum absolute error was 0.067470. Relative token-error tails
are much larger around reference values near zero and should not be interpreted
without the absolute-error metrics.

This is standalone MLP latency, not full-model token throughput. No full
14B integration, coding-prompt evaluation, or inference-speed claim was
performed. The two-pass V execution is numerically excellent but costs four
V-graph calls per MLP. PCIe transfers and host-resident intermediate
activations remain; there is no device-to-device pipeline.

### Hardware, memory, and artifact status

Across the full runs, current throttling remained `0x0`; CPU temperature
peaked at 58.7 C and NPU at 47 C. Host process peak RSS in the integrated
run was 575.5 MiB. `MemAvailable` remained above 6.5 GiB and swap remained
unused. CMM was stable at 87 MiB with all four factor sessions loaded and
returned to the 65 MiB idle baseline. AXCL-SMI attributed 43,916 KiB to the
already-running PID 1352 service at idle; no service was stopped or changed.
The existing nonfatal AXCL log-permission warning persisted.

The supplied compact artifact is 54.94 MiB versus the 405 MiB BF16 MLP
payload (7.37x file-storage reduction). This does not establish an equivalent
full-model CMM reduction: the factor graphs are reused, the down weights are
host-resident, and the 42.19 MiB repacked down buffer is not an AXModel.

JSON results and raw logs were copied into the local `benchmarks/` directory.
The full numerical NPZ comparison artifacts remain on the Pi to avoid an
unrequested large download; their paths and SHA256 values are:

| Artifact on Pi | Bytes | SHA256 |
|---|---:|---|
| `benchmarks/compact_layer01_factor_grid_20261201_171840.npz` | 90,180,176 | `a408f299fbcc5ccae0cdfc9a6b52f8f71748c0b1994fb3844b970d9773ce36aa` |
| `benchmarks/compact_down_layer01_int4_20261201_172003.npz` | 14,645,706 | `19755aa16f3da0a49c9e4e47e104d9c6a4bc547b0a4654eef56be4a9141a4f68` |
| `benchmarks/compact_layer01_physical_mlp_20261201_172316.npz` | 57,582,446 | `1f51eeb121503bc5b25b07570fb33461f981b43c5776afb9ad0710a719a0cce2` |

Canonical JSON files are `compact_layer01_factor_grid_20261201_171840.json`,
`compact_down_layer01_int4_20261201_172003.json`, and
`compact_layer01_physical_mlp_20261201_172316.json`. Corresponding raw logs
are `raw_compact_layer01_factor_grid_256_20261201_171728.log`,
`raw_compact_down_layer01_256_20261201_171917.log`, and
`raw_compact_layer01_physical_mlp_256_20261201_172159.log`.

The standalone gate for layer one is passed. The next distinct milestone is
an experimental full-model integration, preserving the existing persistent-KV
runtime and comparing coding prompts against its baseline. No training,
Pulsar2 compilation, dependency/environment changes, service changes, or
`DESIGN.md` edits were made.

## Objectives D-F follow-on investigation — 2026-12-01

### Objective D — reusable physical compact runtime

`runtime/compact_mlp_physical.py` is a separate reusable runtime. It validates
each `littlebit_compact_v1` manifest and its weight SHA256, derives factor
shapes from the manifest dimensions, preserves each layer's gate/up scales,
and uploads packed V/U tiles into the existing four factor graphs. The layer
state is invalidated before a switch and committed only after all four
uploads succeed; the down-kernel adapter is recreated from the newly selected
packed down weights. `switch_history` records elapsed switch time, packed
upload bytes, upload count and the explicit state-reset marker.

Layer 2 is structurally compatible with layer 1: both staged manifests have
the same hidden, intermediate and rank dimensions and the same encodings. Its
manifest and payload were found on the Pi at
`/home/stevef/littlebit_compact_staging_2b4f0be9/models/littlebit_compact_v1/layer_02`.
No layer-two numerical or held-out validation is claimed because its frozen
reference was not supplied. `benchmarks/test_compact_mlp_switching.py`
exercises layer-1 -> layer-2 -> layer-1 reloads, output repeatability and
CMM snapshots without changing the validated runtime.

The one-row Pi switching smoke test was persisted as
`benchmarks/compact_mlp_switching_20261201_174500.json`. Each switch uploaded
17,580,032 packed bytes through four factor sessions and took 272.93–277.53
ms. CMM remained 87 MiB for all three loads. Reloading layer 1 after layer 2
produced a maximum absolute output difference of exactly 0.0, demonstrating
that the runtime did not retain stale factor weights or calibration state for
this test. This is a switching/compatibility measurement, not layer-two
held-out numerical validation.

### Objective E — native ARM binary-factor feasibility

The isolated implementation consists of
`runtime/cpu_binary_matvec.cpp`, `runtime/binary_factor_int8.py` and
`benchmarks/test_native_binary_factors.py`. It keeps factors packed, unpacks
one 32-value word into a stack tile, and accumulates signed INT8 activations
with ARM dot-product instructions. It compares gate, up, SwiGLU and complete
MLP outputs against the supplied layer-one frozen reference, reports 2/4
thread latency, working/packed bytes, RSS and temperature, and uses the
88.06 ms physical MLP result as a comparison baseline. It does not expand a
factor matrix into FP32.

The Pi build and 256-row measurements completed as separate artifacts
`benchmarks/native_binary_factors_layer01_t2_components_20261201_180000.json`
and `benchmarks/native_binary_factors_layer01_t4_components_20261201_180000.json`.
The 2-thread / 4-thread results were:

| Metric | 2 threads | 4 threads |
|---|---:|---:|
| V, two passes per branch (mean) | 4.76 ms | 2.96 ms |
| U per branch (mean) | 6.35 ms | 3.79 ms |
| Complete gate+up (mean) | 22.79 ms | 14.16 ms |
| Complete MLP (mean / P95) | 27.04 / 27.67 ms | 18.56 / 22.76 ms |
| MLP relative L2 vs compact reference | 1.3032% | 1.3032% |
| Mean row cosine | 0.999909 | 0.999909 |

Packed factor bytes were 17,580,032 and reported working arrays were
47,710,208 bytes; peak process RSS was approximately 318 MiB. Relative to
the 88.06 ms physical NPU-factor baseline, the isolated ARM path was 3.26x
faster at two threads and 4.74x faster at four threads in this benchmark.
These are measured experimental results, not a production throughput claim.

A bounded four-run, 256-row four-thread stability check completed with
`vcgencmd get_throttled` remaining `0x0` after every run. The benchmark
reported 68.6°C on the component run, the repeated run ended at 70.8°C,
and a subsequent idle check measured 60.9°C. No memory or I/O error was
observed. The implementation remains experimental packed-factor unpacking;
it is not evidence of native binary arithmetic because each packed word is
unpacked into a small signed working tile before the ARM dot product.

### Objective F — full-model integration feasibility

The persistent-KV AXModels currently expose a fused transformer layer:
attention, normalization, residuals and MLP are not separately addressable.
Their decode signature is K/V cache input `[1,1023,1024]`, token hidden input
`[1,1,5120]`, mask `[1,1,1024]`, indices `[1,1]`, with K/V outputs
`[1,1,1024]` and hidden output `[1,1,5120]`; prefill uses the corresponding
128-token group. There is no documented attention-only output. Replacing the
layer-one MLP therefore requires a new attention-only graph (or a full
software reconstruction of that layer), and no compilation was started.

An attention-only graph would need inputs for the post-attention residual and
the layer's post-attention normalization path, explicit K/Q/V/O projection
weights and biases, RoPE/GQA/cache tensors, causal mask and position indices,
and an output retaining the exact hidden-state dtype and residual convention.
It would need the same BF16 hidden/KV boundary, S4/S8 quantization calibration
where applicable, prefill/decode shape groups, cache slot semantics and
Pulsar2 AX650 configuration as the existing model. Its compiled CMM and
intermediate-buffer cost are unknown until a graph and compiler report exist.

`runtime/cpu_transformer_int4.py` is an alternative experimental route. It
implements attention, RMSNorm, QKV biases, RoPE, GQA, softmax, O projection,
residuals and a conventional dense INT4 MLP on the CPU, but its activation
quantization and CPU attention numerics differ from the fused S4 AXModel.
Using it to replace only the compact MLP would conflate attention
quantization error with compact-MLP error; no integration claim is made.

## L29-L33 — compiler exposure and rank-cost controls

Pulsar2 4.2 inspection found no generic INT2, INT4, binary or packed-weight
datatype. `llm_build` exposes conventional model-level S4, but no supported
interface was found for applying those kernels to arbitrary LittleBit
projections. The existing `down_proj_4w8f.onnx` asset is a FLOAT MatMul with
no quantization annotations, so it does not demonstrate NPU INT4 execution.

The corrected rank controls retained the constant-packed V graph and used
validated factor prefixes. They were checked on 256 frozen inputs and both
independently quantized residual passes:

| Rank | AXModel B | Params B | Mean / P95 ms | Rel. L2 | CMM after load |
|---:|---:|---:|---:|---:|---:|
| 1024 | 683,513 | 663,908 | 2.935 / 2.979 | 6.27e-8 | 19 MiB |
| 2048 | 1,363,401 | 1,327,540 | 5.168 / 5.338 | 6.28e-8 | 19 MiB |
| 3072 | 2,043,641 | 1,991,172 | 7.443 / 7.687 | 6.28e-8 | 20 MiB |
| 3584 | 2,383,718 | 2,322,988 | 8.585 / 8.849 | 6.28e-8 | 20 MiB |

Compiler estimated cycles were 1,249,692, 2,501,159, 3,752,630 and
4,378,363. Latency and compiled storage scaled approximately linearly with
rank. These are execution-cost controls, not evidence that a lower-rank
factorization preserves model quality. The next credible step is a supported
custom low-bit/fused operator contract; further equivalent Gather graph
compilations are not justified by this matrix.
