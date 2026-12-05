# M60B Report — NEON CPU Attention & 0.5B→14B Coding Acceptance

Date: 2026-12-05
Target hardware: Raspberry Pi 5 (`stevef@192.168.1.60`, 4× Cortex-A76, 7.9 GiB RAM), AX8850 idle (`18 MiB` CMM, `44°C`, `vcgencmd get_throttled=0x50000` historical only).

> **Scope note:** Zero Pulsar2 compilation performed. **Measured** Pi 5 results and **estimated** end-to-end Option A projections are separated explicitly below.

---

## Step 1 — Measured: NEON + OpenMP Batch-4 CPU Tail (`tail_batch4_neon.log`)

- **Source & log:** [bench_tail_batch4_neon_attn.cpp](file:///home/stevef/dev/littlebit.axcl/benchmarks/m60/bench_tail_batch4_neon_attn.cpp), [tail_batch4_neon.log](file:///home/stevef/dev/littlebit.axcl/benchmarks/m60/tail_batch4_neon.log)
- **Self-test gate (PASS):**
  - `SELF_TEST attn_scalar_vs_neon`: `pos=64` `max_abs_diff = 2.23517e-08`, `pos=512` `max_abs_diff = 7.45058e-09`
  - `SELF_TEST layer42` (NEON attention `step_b4` vs 4× `step_b1`): `pos=64` `max_abs_diff = 0`, `pos=512` `max_abs_diff = 0`

| `pos` | Tail-6 Total (`ms`) | `ms/tok` | Attention (`ms`) | GEMM+Other (`ms`) | vs M60 Scalar Tail-6 | Linear Extrap `8L / 10L / 14L` (`ms`) |
|---:|---:|---:|---:|---:|---:|---|
| 64 | 152.377 | 38.094 | 1.247 | 151.126 | 134.104 ms (baseline) | 203.169 / 253.962 / 355.546 |
| 512 | **156.304** | **39.076** | **6.519** | 149.781 | **204.624 → 156.304 ms (−48.32 ms)** | **208.406 / 260.507 / 364.710** |
| 1024 | 179.966 | 44.991 | 13.699 | 166.262 | — | 239.954 / 299.943 / 419.920 |
| 2048 | 200.579 | 50.145 | 27.472 | 173.103 | — | 267.439 / 334.298 / 468.017 |

Key finding: parallelizing GQA across `(batch=4 × 8 KV heads)` with 5-query-head NEON `vfmaq_f32` reuse keeps CPU attention at just **`6.5 ms` at `pos=512`** and **`27.5 ms` at `pos=2048`** across 6 layers (`4` threads).

---

## Step 2 — Measured: 0.5B INT4 CPU Draft → 14B Coding Acceptance (`acceptance_14b.log`)

- **Reference traces:** 5 greedy coding responses (`p1`–`p5`, `363` visible tokens / `368` total incl. EOS) from [hybrid_kv_five_persistent_20261201_134932.json](file:///home/stevef/dev/littlebit.axcl/benchmarks/hybrid_kv_five_persistent_20261201_134932.json), exported to [m60b_targets.json](file:///home/stevef/dev/littlebit.axcl/benchmarks/m60/m60b_targets.json).
- **Source & log:** [bench_acceptance_14b.cpp](file:///home/stevef/dev/littlebit.axcl/benchmarks/m60/bench_acceptance_14b.cpp), [acceptance_14b.log](file:///home/stevef/dev/littlebit.axcl/benchmarks/m60/acceptance_14b.log)
- **Scheduling:** Exact M41E deferred-last-proposal speculative loop at `threads=2` on `models/cpu_draft_05b_int4/`.
- **Exactness:** `EXACT_TRACE_MATCH=PASS` (`368/368` tokens identical) for `m4`, `m6`, and `m8`.

| Width | Proposals/cycle (`k`) | Acceptance Rate | Visible `tok/cycle` | All `tok/cycle` | Draft `ms/cycle` (measured) | Full / Cache-only Calls |
|---|---:|---:|---:|---:|---:|---:|
| **`m4`** | 3 | **89.333%** (`268/300`) | **3.630** | **3.680** | **106.546 ms** | 300 / 81 (`100` cycles) |
| **`m6`** | 5 | **88.235%** (`300/340`) | **5.338** | **5.412** | **161.879 ms** | 340 / 48 (`68` cycles) |
| **`m8`** | 7 | **77.945%** (`311/399`) | **6.368** | **6.456** | **219.734 ms** | 399 / 38 (`57` cycles) |

Per-prompt visible `tok/cycle` for `m4` (`p1`–`p5`): `3.400` (`86.7%`), `3.826` (`95.7%`), `3.632` (`89.5%`), `3.533` (`86.7%`), `3.579` (`86.8%`).

---

## Step 3 — Updated Estimated Option A `m4` Throughput (NOT YET MEASURED)

Combining **measured** Step 1 NEON CPU tail, **measured** M60 `threads=4` CPU head (`55.861 ms`), **measured** Step 2 CPU 0.5B draft (`106.546 ms/cycle`, `3.630 vis/cycle`), and **measured M51B-D** width-4 NPU execution (`8.833 ms/layer` at cap 512) + estimated native IO/KV D2D (`25–30 ms`):

| Split (NPU + CPU) | Est. Context | NPU `m4` (est. `ms`) | CPU Tail b4 (`ms`, `pos=512 / 1024`) | Head b4 (`ms`) | Draft (`ms`) | Cycle Total (`ms`) | Est. Speed (`3.630 vis/cyc`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `40 NPU + 8 CPU` | ~2K `m4` (est.) | ~383.3 | 208.4 / 240.0 | 55.9 | 106.5 | **754.1 / 785.7** | **4.81 / 4.62 tok/s** |
| `38 NPU + 10 CPU` | ~4K `m4` (est.) | ~363.7 | 260.5 / 299.9 | 55.9 | 106.5 | **786.6 / 826.0** | **4.61 / 4.39 tok/s** |
| `34 NPU + 14 CPU` | 8K `m4` (~6,691 MiB est.) | ~325.3 | 364.7 / 419.9 | 55.9 | 106.5 | **852.4 / 907.6** | **4.26 / 4.00 tok/s** |

*Upside note (unmeasured):* `m6` achieved `5.338 vis/cyc` (`88.2%` acceptance, `161.9 ms` draft/cycle). If `m6` verification on AX8850 + batch-6 CPU tail fits cleanly and scales sub-linearly in latency (as `m4` did), `m6` could push Option A above **`5.5–6+ tok/s`**.

---

## Recommended Next Step (awaiting approval)

Before committing to a full `parallel 2` 38–40 layer 14B build, approve a tiny **2-layer Pulsar2 `parallel 2` probe on OMEN**:
1. Compile **2 layers** of 14B S4 at `kv_cache_len=2047` and `4095` with `m4` (and test whether `m6` compiles/fits), then load & time on `192.168.1.60` to measure exact per-layer CMM and width-4/width-6 NPU ms/layer.
2. From those exact numbers, lock in the `40+8 (2K)` vs `38+10 (4K)` split and `m4` vs `m6` verification width before running the full build.
