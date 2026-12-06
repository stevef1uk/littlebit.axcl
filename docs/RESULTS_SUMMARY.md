# Results summary — updated 6 December 2026

## Current Deployed Models (6 December 2026)

Two OpenAI-compatible deployments are validated on one Raspberry Pi 5 (8 GB) + single AX8850 (`7,040 MiB` CMM, `18 MiB` idle cleanup):

| Deployment | Scope / Workload | Decode | Prefill | AX8850 CMM | Evidence |
|---|---|---:|---:|---:|---|
| **7B (`M63` 8K `m6`)** | `5` coding prompts (`227` in / `454` vis out, `82.9%` acc, `SPEC_EQ_GREEDY=PASS`) | **`9.886 tok/s`** | **`18.926 tok/s`** | **`5,066 MiB`** | `benchmarks/m63/M63_REPORT.md` |
| **7B (`M63` long ctx)** | `512` / `2,048` / `4,525` (`NEEDLE_PASS=YES`, `100%` acc) | `8.037 / 6.626 / 4.195` | `22.704 / 15.668 / 10.390` | `5,066 MiB` | `benchmarks/m63/pi_m63_8k_needle.log` |
| **7B (`M44C`, 2K ctx)** | `3` ref prompts (`177` tok, exact vs M31) | **`7.774 tok/s`** | `~5 tok/s` | `4,892 MiB` | `benchmarks/m44c/README.md` |
| **7B (`M44C`, HumanEval-50)** | Matched `50` tasks (`seed=2029`), **`43/50 (86.0%) pass@1`**, `89.1%` acc | **`8.531 tok/s`** | **`5.222 tok/s`** | `4,892 MiB` | `benchmarks/m62/HUMANEVAL50_REPORT.md` |
| **7B (`M44C` / `M48`)** | `256`-tok coding / `1,007`-tok M45 / M48 tool trip | `8.024` / `6.073` / `9.525` | `~4.8–5 tok/s` | `4,892 MiB` | `docs/DESIGN.md` §9.73–9.78 |
| **14B (`M60` 1K seq)** | `42` NPU + `6` CPU C++ sequential baseline | `1.946 tok/s` | `~5.14 s` TTFT | `6,660 MiB` | `benchmarks/m60/M60_REPORT.md` |
| **14B (`M62` 4K `m6`)** | `5` coding prompts (`363` vis tok, `86.7%` acc, `362/363` vs ref) | **`5.388 tok/s`** | **`5.642 tok/s`** | **`6,718 MiB`** | `benchmarks/m62/M62_REPORT.md` |
| **14B (`M62`, HumanEval-50)** | Matched `50` tasks (`seed=2029`), **`40/50 (80.0%) pass@1`**, `87.1%` acc | **`5.619 tok/s`** | **`7.651 tok/s`** | `6,718 MiB` | `benchmarks/m62/HUMANEVAL50_REPORT.md` |
| **14B (`M62` long ctx)** | `512`-tok / `1,500`-tok prompts (`96` gen tok, `100%` acc) | `4.739 / 4.350 tok/s` | `7.413 / 5.938 tok/s` | `6,718 MiB` | `benchmarks/m62/pi_m62_4k_m6.log` |
| **14B (`M62` tool trip)** | Live 2-turn `get_weather("Paris")` HTTP round trip | **`6.343 / 4.505 tok/s`** | **`5.388 / 7.661 tok/s`** | `6,718 MiB` | `docs/DESIGN.md` §9.96 |

Key supporting M60–M61 measurements (`benchmarks/m60/M60B_REPORT.md`, `benchmarks/m61/M61_REPORT.md`):
- **Pi 5 CPU 0.5B INT4 draft (`models/cpu_draft_05b_int4/`):** **`35.154 tok/s`** (`28.45 ms/tok` at `threads=2`), **`0 MiB` CMM**, `352.1 MiB` host RSS.
- **Native C++ KV prefix-aliasing (`m61/test_kv_alias.cpp`):** reduced 4K NPU layer CMM from `202.0` to **`176.500 MiB/layer`** (`0` bit diffs), enabling `38` NPU + `10` NEON CPU layers inside `7,040 MiB` CMM.

---

## Historical Research Results — 1 December 2026

| Experiment | Result | Scope |
|---|---|---|
| Conventional Pi hybrid | 0.915 tok/s | 42 NPU layers, six CPU layers |
| Persistent device KV | 1.772–1.774 tok/s | Initial addition validation; 12 matched logit comparisons exactly equal |
| Physical layer-zero MLP | 68.860 ms; 12.872% teacher-relative error | 4096 validation rows |
| Layer-one compressed MLP | 54.936 MiB calculated payload; 15.878% test error | Software simulation, not physical deployment |
| Two-layer cumulative block | 8.633% relative error | Development test split |
| Progressive compensation | 0.100% relative improvement | Not adopted by default |
| Two-layer full-model coding | 4/5; 377 tokens; 816.019 s | OMEN, manual smoke-test assessment |

The historical BF16 score is 4/5, but its JSON is incomplete. Recover the surviving log before claiming exact response equivalence. The five prompts and repeatedly examined development corpus do not establish general coding quality. Extended Pi validation remains outstanding. The 48-layer payload extrapolation is not a measured full-model footprint.

See [DESIGN](DESIGN.md) for methods, evidence paths and historical results, and [OVERVIEW](OVERVIEW.md) for architecture.

## Compact MLP follow-on status

The standalone layer-one physical result remains 88.06 ms mean latency and
1.3030% relative L2 error against the frozen compact reference. A reusable
manifest-driven physical runtime and separate packed ARM binary-factor
benchmark were added without changing validated runtimes. Layer 2 is
dimension/encoding compatible by manifest inspection, but held-out numerical
validation is deliberately not claimed.

The persistent-KV AXModels fuse attention with the MLP and expose no
attention-only output, so full-model compact-MLP replacement is blocked
pending new attention-only graph signatures/configuration or a clearly
separated CPU-attention experiment. No Pulsar2 compilation, training, GPU
workload, service change or compression-asset modification was performed.

The layer-switching smoke test did run: each layer-1/layer-2 upload transferred
17,580,032 packed bytes in 272.93–277.53 ms, held CMM at 87 MiB, and restored
layer-1 output exactly after a layer-2 switch. Layer-2 held-out validation
remains pending its frozen reference. Native ARM binary-factor measurements
completed at 27.04 ms mean with two threads and 18.56 ms with four threads
for the complete MLP, with 1.3032% relative L2 error and 0.999909 mean
cosine against the compact reference. A bounded repeated run ended at 70.8°C
with throttling clear; this remains an isolated experimental benchmark.

## AX8850 full-width controls

The full constant-S8 U control measured 6.141 ms mean / 6.207 ms P95 on the
Pi, with a 51,486,831-byte AXModel and 3,712-byte H2D / 55,296-byte D2H
payloads. Its random-input relative L2 was 0.259851 because this is a coarse
S8 performance control, not compact-reference calibration.

Existing runtime-packed full-width controls measured 19.291 ms mean for V and
50.459 ms mean for U. Constant-S8 full V measured 3.044 ms mean. The controls
therefore suggest roughly 12.28 ms for two V passes plus U before SwiGLU and
down projection, but this is an extrapolation rather than a complete MLP
measurement. The corrected packed-binary U result is recorded below.

## Corrected constant-packed full-width factors

After correcting transposed tile packing and using a unit LUT with FP32
accumulator output, full-width packed factors matched the frozen layer-one
arithmetic:

| Graph | AXModel | Mean / P95 | Relative L2 |
|---|---:|---:|---:|
| V 5120 -> 3712 | 2,470,842 B | 8.920 / 9.237 ms | 6.28e-8 |
| U 3712 -> 13824 | 6,636,935 B | 24.666 / 25.061 ms | 1.88e-8 |

Batch-two V measured 17.958 ms for two rows and two residual passes
(8.979 ms per row), with relative L2 7.10e-8 and cosine 1.0. The complete
two-branch packed component estimate is approximately 84.99 ms before
SwiGLU, down projection and orchestration, so constant packed storage alone
does not approach the approximately 5.36 ms system-level MLP budget.

## L29-L33 compiler and rank findings

Pulsar2 4.2 exposes model-level S4 through `llm_build`, but no arbitrary
custom S4 projection interface. The generic schemas expose integer types
through S8 and custom-op hooks, but no INT2, INT4, binary or packed-weight
datatype. The existing 4w8f down asset is a FLOAT ONNX MatMul without
quantization metadata; NPU INT4 down execution remains unproven.

Constant-packed V rank controls were compiled and measured separately on the
Pi using validated layer-one factor prefixes:

| Rank | AXModel | Mean / P95 | CMM after load | Relative L2 |
|---:|---:|---:|---:|---:|
| 1024 | 683,513 B | 2.935 / 2.979 ms | 19 MiB | 6.27e-8 |
| 2048 | 1,363,401 B | 5.168 / 5.338 ms | 19 MiB | 6.28e-8 |
| 3072 | 2,043,641 B | 7.443 / 7.687 ms | 20 MiB | 6.28e-8 |
| 3584 | 2,383,718 B | 8.585 / 8.849 ms | 20 MiB | 6.28e-8 |

Latency, compiled parameter storage and compiler cycle estimates scale
approximately linearly. This is a hardware-cost diagnostic, not a
compression-quality result. The next credible step is obtaining a supported
custom low-bit/fused operator contract rather than compiling more equivalent
Gather graphs.

## L34 low-bit capability investigation

Official AXERA Pulsar2 documentation confirms AX650N/AX8850 support and
model-level `llm_build2` weight choices including `s4` and `s8`. It does not
document arbitrary custom S4 projections, packed binary/INT2 matrix
multiplication, NPU-targeted CustomOp registration or generic INT4 down
projection.

Public reverse engineering of compiled AXERA models confirms that S4 has a
packed nibble weight layout and a distinct NPU program. A separate unofficial
project uses private `axnn` DSL/backend monkey-patching to present U8 storage
as an S4 `AxQuantizedMatMul` operand, but its demonstrated target is AX620E
CONV, not AX650/AX650N. This is a hypothesis requiring vendor confirmation,
not a supported route.

Decision: **compiler/API exposure remains the blocker; suspend further NPU
compilation pending AXERA guidance.** The unsent support-request draft is
`research/AXERA_SUPPORT_REQUEST_L34.md`.

## M59A-M59C persistent host K/V milestone — 5 December 2026

M59A captured the persistent 14B baseline on the Raspberry Pi using 42 resident
NPU layers, six CPU INT4 tail layers, context capacity 1023 and the existing
two-thread configuration. The measured host K/V arrays were
`(42, 1, 1023, 1024)` BF16 arrays: 87,994,368 bytes each, 175,988,736 bytes
(167.836 MiB) combined. CPU-tail K/V caches were separate FP32 allocations
totalling 50,282,496 bytes (47.953 MiB). Persistent and conventional logits
were bit-identical at prompt lengths 8, 20 and 39; greedy token IDs matched.
Maximum-context decode reached position 1023 without a cache-bound error.

M59B traced ownership and lifetime. Conventional `HybridLLM` uses host K/V for
NPU cache staging and must retain them. Persistent device-KV execution keeps
K/V on device; its host K/V arrays were allocated by inherited construction
and cleared by inherited reset but their contents were not uploaded or read.
The audit proposed a persistent-only allocation path. M59A CMM was 18 MiB
baseline, 6,658 MiB peak and 18 MiB after cleanup. The post-cleanup process
RSS/VmHWM sample was 2,056.984 MiB; active-stage RSS peaked at 2,016.844 MiB,
so cleanup RSS was not treated as a CMM or host-allocation measurement.

M59C implemented `allocate_host_kv=True` by default in `HybridLLM` and
`allocate_host_kv=False` explicitly in `PersistentHybrid`, with persistent
reset and decode adjusted without changing device K/V I/O, prefill or decode
algorithms. Persistent host K/V descriptors were absent with zero bytes.
Measured RSS reductions versus M59A were 87.672 MiB after construction,
140.313 MiB after prefill, 132.953 MiB at maximum context and 143.813 MiB at
cleanup. CPU-tail K/V sizes and CMM were unchanged. Persistent versus
conventional logits remained bit-identical with maximum absolute difference
0.0, greedy IDs matched, maximum context reached position 1023, and a
repeated reset generation matched exactly. The conventional M59C capture also
matched the M59A conventional reference exactly.

Evidence is preserved under `experiments/m59a_baseline/`,
`experiments/m59b/` and `experiments/m59c/`. This milestone does not test
other runtime subclasses, alternate model configurations, longer coding
quality, allocator-level RSS reclamation, or removal of conventional host K/V
staging.
