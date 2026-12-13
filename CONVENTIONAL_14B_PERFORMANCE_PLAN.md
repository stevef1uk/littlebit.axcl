# Conventional Qwen2.5-Coder-14B Performance Plan

Date: 2026-12-02

## Executive decision

Keep the validated conventional persistent-KV runtime as the control:

- 42 resident NPU transformer layers.
- Six CPU INT4 layers.
- Persistent device-side K/V buffers.
- 1.838 tok/s in the matched short run; 1.795 tok/s in the longer
  validated run.
- 544.15 ms/token in the corrected matched comparison.
- 6658 MiB runtime CMM, 18 MiB after cleanup.

The shortest practical route to 3 tok/s is not vendor migration or dynamic
layer loading. It is reducing the NPU per-layer execution/IO path and
removing avoidable CPU INT4 allocations. The 5 tok/s target requires a
substantial new fused or faster NPU execution path; adding one resident layer
alone cannot achieve it.

No production runtime, service, model artifact or dependency was changed.
LittleBit integration, split-layer compilation and compression work remain
suspended. The accepted layer-47 hybrid and six-instance evidence are
preserved.

## Per-token latency breakdown

The existing instrumented baseline was supplemented with two short runs:
prefill-only and prefill plus one decode. Their difference isolates one decode
call for the same prompt and settings. The raw isolated decode was
586.74 ms/token; the longer matched run measured 544.15 ms/token, so the
figures below are representative phase measurements rather than a new
steady-state benchmark.

| Component | Measured/inferred time | Share of 544.15 ms baseline* | Evidence and qualification |
|---|---:|---:|---|
| NPU transformer execution | **371.62 ms** | **68.3%** | Measured prefill-minus-one-decode difference; 42 layers, approximately 8.8 ms each |
| Device-to-device K/V updates | **70.87 ms** | **13.0%** | Measured difference; persistent device cache slot copies |
| Host-to-device transfers | **27.04 ms** | **5.0%** | Measured difference |
| Device-to-host transfers | **8.42 ms** | **1.5%** | Measured difference |
| AXCL context synchronization | **1.19 ms** | **0.2%** | Measured difference |
| CPU layers 42-47 | **approximately 114 ms** | **approximately 21.0%** | Inferred from six-layer CPU totals across the matched run; phase-specific single-run subtraction was noisy |
| CPU attention | **approximately 30–45 ms** | **approximately 5.5–8.3%** | Inferred subset of CPU layer work; no separate attention timer exists |
| CPU gate/up/down MLP | **approximately 65–85 ms** | **approximately 12.0–15.6%** | Inferred subset; seven INT4 matvecs dominate each CPU layer |
| Output head | **approximately 60–90 ms warm** | **approximately 11.0–16.5%** | Existing CPU-head evidence; first head call can be approximately 1 s cold |
| Sampling | **negligible** | **<0.1%** | Greedy NumPy selection over valid IDs |
| Python/orchestration and residual | **not independently isolated** | **not assigned** | Existing wrapper does not time every Python operation independently |

\* Shares are each component divided by the 544.15 ms steady-state wall-clock
baseline. They are **not additive**: the API-level NPU timings include
sub-operations whose host-side calls can overlap or have asynchronous device
completion, while CPU/head values are inferred from separate measurements.
The only additive wall-clock remainder that can be claimed from the isolated
decode is approximately 107.6 ms after subtracting the measured NPU execute,
transfer and context phases; it must not also be counted as CPU/head time
without a dedicated matched timer.

The phase measurements sum close to the observed decode wall time after
allowing for CPU/head measurement uncertainty and wrapper boundaries. The
previous aggregate instrumentation totals included the 39-token prefill and
must not be divided by decode-token count.

### Three largest bottlenecks

1. **NPU transformer execution:** approximately 372 ms/token.
2. **CPU tail layers:** approximately 114 ms/token.
3. **Persistent K/V device-to-device updates:** approximately 71 ms/token.

The output head is a close fourth bottleneck at approximately 60-90 ms warm.
H2D, D2H and context synchronization together are approximately 37 ms and
are not the primary cause.

## Idealized throughput ceilings

Using a 544.15 ms/token steady-state baseline and subtracting one component
at a time gives an upper-bound sensitivity estimate, not a promised result:

| Hypothetical change | Remaining time | Ceiling |
|---|---:|---:|
| Eliminate NPU execution time | approximately 172 ms | **5.8 tok/s** |
| Eliminate CPU tail work | approximately 430 ms | **2.3 tok/s** |
| Eliminate K/V D2D copies | approximately 473 ms | **2.1 tok/s** |
| Eliminate warm output-head cost | approximately 470-484 ms | **2.1-2.3 tok/s** |
| Eliminate H2D+D2H+context | approximately 507 ms | **2.0 tok/s** |

To reach 3 tok/s, at least approximately 211 ms/token must be removed from
the 544 ms baseline. To reach 5 tok/s, approximately 344 ms/token must be
removed. These targets require NPU-side execution/IO improvements, not only
CPU tuning.

## Conventional optimization opportunities

### 1. NPU residency and layer partition

The current CMM headroom is 382 MiB. Retaining the 128 MiB safety reserve
leaves a nominal 254 MiB. Complete NPU layers have historically added about
158 MiB each, so **one additional complete layer appears to fit** at roughly
6816 MiB, leaving approximately 224 MiB free. This is a capacity estimate
that still needs a controlled load/reset check.

Moving one CPU tail layer to NPU would save its CPU attention and MLP work but
add one NPU execution and its IO/K/V operations. The expected net gain is
small, likely a few to approximately ten milliseconds per token, not a route
to 3 tok/s. It also requires a runtime partition change and a new memory
validation; it must not overwrite the 42-layer baseline.

### 2. Avoidable CPU allocations

The native INT4 kernel allocates and fills `std::vector<int8_t> x` and
`std::vector<float> scales` on every matvec. Python also creates a fresh
output array and may copy inputs through `np.ascontiguousarray`. Each CPU
layer step performs seven large matvecs, so this creates repeated allocator
traffic.

The highest-confidence software optimization is a bounded workspace design:

- reuse quantized activation and scale buffers per CPU layer/thread;
- reuse output buffers where call ordering permits;
- avoid redundant contiguous copies;
- keep the current read-only memmap weights and numerical layout;
- compare 1, 2 and 4 OpenMP threads under identical thermal conditions.

This is measured code structure, but its speedup is unmeasured. It should be
tested before changing model partitioning.

### 3. CPU INT4 kernel efficiency

The kernel uses ARM dot-product instructions and OpenMP over output rows.
Two threads are the validated setting. More threads may help individual
matvecs but can contend with AXCL host work, PCIe traffic and Python
orchestration. The kernel currently recomputes activation quantization scales
for every projection, which is required for the present per-matvec numerical
contract but may be shareable for compatible projections only after exact
numerical validation.

No new kernel or sustained benchmark campaign is authorized by this
investigation. The first bounded experiment should measure workspace reuse
and thread counts 1/2/4 on the existing six-layer CPU path.

### 4. Persistent K/V and hidden-state IO sharing

Persistent K/V is already retained on device. The Python path still downloads
each layer's hidden output and uploads it into the next layer. The measured
H2D+D2H total is approximately 35 ms/token, while K/V D2D copies are
approximately 71 ms/token.

The vendor C++ runtime contains hidden-state IO sharing and device buffer
chaining for resident complete layers. It may reduce hidden-state transfers,
but it is not a drop-in replacement: it expects the vendor's complete-layer
ABI and lifecycle. A narrowly scoped Python/AXCL buffer-sharing experiment
could target the 35 ms component without changing model artifacts, but its
private AXCL assumptions require careful isolation.

### 5. AX-LLM vendor runtime

The prior audit verified that AX-LLM supports complete per-layer filename
selection, persistent K/V handling, CMM guards and optional dynamic loading.
It does not provide an MLP hook and cannot directly consume the existing
LittleBit factor graphs.

Its dynamic loading mode is expected to **harm** sustained decode for this
baseline: layers are loaded/evicted during the loop and the source disables
decode IO sharing when dynamic loading is enabled. It may lower CMM for a
memory-constrained model, but it does not address the 6658 MiB baseline
performance bottleneck. A vendor comparison is not justified before the
Python workspace/IO issue is bounded.

## 7B fallback inventory

At the time of this investigation, no Qwen2.5-Coder-7B-Instruct checkpoint,
ONNX graph, AXModel directory or working 7B runtime was found in the
repository or under `/home/stevef` on the Pi. The checkpoint has since been
reported as downloaded on OMEN, but it has not been exported, compiled,
deployed or benchmarked in this investigation. Existing smaller artifacts
are:

- Qwen2.5-Coder-0.5B S4 artifacts.
- Qwen2.5-Coder-3B artifacts outside this repository on the Pi.
- Qwen3 1.7B artifacts.
- Qwen3-VL 2B artifacts.
- The validated Qwen2.5-Coder-14B artifacts.

No 7B benchmark was run here. The next 7B decision requires confirming the
OMEN checkpoint path and quantization/export state, then producing a
fully-NPU-resident conventional artifact under separate approval. There is
currently no measured 7B throughput, CMM, TTFT or thermal result to compare
against the 14B baseline.

## Recommended bounded sequence

1. Preserve the current 42-NPU/6-CPU baseline and all LittleBit evidence.
2. Implement and measure only reusable CPU INT4 workspaces plus thread
   settings 1/2/4.
3. If worthwhile, perform one isolated hidden-state IO-sharing experiment
   against the same compiled 42-layer artifacts.
4. Separately test loading one additional complete NPU layer, with the
   128 MiB safety reserve and cleanup gate.
5. Re-measure decode throughput and coding output reproducibility after each
   change; do not combine changes without attribution.
6. Treat 3 tok/s as requiring a significant NPU execution/IO improvement.
   Treat 5 tok/s as requiring a new fused or materially faster NPU path.

The shortest route to a usable coding model is therefore: preserve the
conventional persistent-KV runtime, remove CPU allocator overhead, then
evaluate hidden-state IO sharing. Do not migrate to AX-LLM or resume
LittleBit/split-layer work unless later quality or deployment evidence
changes the strategy.

## Evidence

- `benchmarks/m23_instrumented_baseline_20261202.json`
- `benchmarks/m23_instrumented_baseline_prefill1_20261202.json`
- `benchmarks/m23_instrumented_baseline_prefill_decode1_20261202.json`
- `benchmarks/m23_persistent_kv_baseline_20261202.json`
- `runtime/qwen14b_hybrid_persistent_kv.py`
- `runtime/cpu_transformer_int4.py`
- `runtime/cpu_matvec_int4.cpp`
- `runtime/cpu_head_int4.py`
- `M23_VENDOR_RUNTIME_AUDIT.md`
- `M23_PHYSICAL_SCALING_REPORT.md`
