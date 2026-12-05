# M60 Report — Option A Zero-Compile Validation (14B Hybrid + CPU 0.5B Draft)

Date: 2026-12-05
Target hardware: Raspberry Pi 5 (`stevef@192.168.1.60`, 4× Cortex-A76, 7.9 GiB RAM) + AX8850 / AX650N (`7,040 MiB` CMM, AXCL 3.6.4).

> **Scope note:** All existing runtime/M44C/experiment files were left untouched. No Pulsar2 compilation was performed. **Measured** results and **estimated** cycle projections are separated explicitly below.

---

## Summary & Answer on Speculative Decoding

- **`benchmarks/m60/native_14b_hybrid` does NOT yet use the 0.5B speculative draft.** It runs **sequential** (batch-1) decode on the existing 42-NPU + 6-CPU 1K 14B hybrid models (`models/qwen_coder_14b_s4_ctx1024/`), because those AXModels only have batch-1 decode (`group 0`) and batch-128 prefill (`group 1`), not `m4` (batch-4 verification) groups.
- M60 independently measured the three Option A building blocks needed before authorizing an `m4` compile:
  1. **Batch-4 CPU tail & head GEMM** (`bench_tail_batch4`): **`2.71×` speedup** on the 6-layer tail (`134.10 ms` for 4 tokens at 4 threads, `pos=64`) and **`2.91×` speedup** on the INT4 LM head (`55.86 ms` for 4 tokens), bitwise exact (`max_abs_diff = 0.0`).
  2. **Pi 5 CPU 0.5B INT4 draft** (`bench_draft_05b_cpu`, `models/cpu_draft_05b_int4/` = `294.70 MiB`): **`35.154 tok/s`** (`28.45 ms/tok` full decode, `21.73 ms/tok` cache-only) at 2 threads, **`0 MiB` AX8850 CMM**, `352.1 MiB` host RSS, coherent Python output matching `17/17` 14B tokens before EOS on `add_numbers`.
  3. **Native C++ 1K 14B hybrid** (`native_14b_hybrid`): exact `18/18` greedy token ID match vs M59C, reset reproducibility PASS, **`1.946 tok/s`** (`513.96 ms/tok`, `5.14 s` TTFT) vs Python `1.84 tok/s` (`543 ms/tok`, `8.32 s` TTFT), `0.013 ms/tok` orchestration overhead, clean `18 MiB` idle CMM teardown.

---

## Step 1 — Measured: Batch-1 vs Batch-4 CPU Tail & Head (`tail_batch4.log`)

- **Self-test gate:** `SELF_TEST projection max_abs_diff=0`, `layer42 max_abs_diff=0`, `head max_abs_diff=0`.
- **Source:** [bench_tail_batch4.cpp](file:///home/stevef/dev/littlebit.axcl/benchmarks/m60/bench_tail_batch4.cpp), [tail_batch4.log](file:///home/stevef/dev/littlebit.axcl/benchmarks/m60/tail_batch4.log)

| Component | Threads | Pos | Batch-1 (`ms/tok`) | 4× Batch-1 (`ms`) | Batch-4 Total (`ms`) | Batch-4 (`ms/tok`) | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6-layer CPU tail | 2 | 64 | 85.337 | 341.348 | 235.150 | 58.787 | 1.452× |
| 6-layer CPU tail | 2 | 512 | 100.217 | 400.868 | 294.345 | 73.586 | 1.362× |
| CPU head (152064) | 2 | — | 38.343 | 153.371 | 103.538 | 25.884 | 1.481× |
| 6-layer CPU tail | **4** | **64** | 90.706 | 362.822 | **134.104** | **33.526** | **2.706×** |
| 6-layer CPU tail | **4** | **512** | 104.764 | 419.054 | **204.624** | **51.156** | **2.048×** |
| CPU head (152064) | **4** | — | 40.633 | 162.532 | **55.861** | **13.965** | **2.910×** |

Key observations:
- **4 threads** is optimal for batch-4 GEMM (`189.97 ms` combined for 6 tail layers + head at `pos=64`), whereas **2 threads** is slightly faster for batch-1 GEMV (`123.68 ms` vs `131.34 ms`).
- Growing KV context from `pos=64` to `pos=512` adds `+70.52 ms` to 6-layer batch-4 (`134.10 → 204.62 ms`) because the current GQA attention loop is scalar and single-threaded; NEON + OpenMP parallelization over heads can compress most of that growth.

---

## Step 2 — Measured: Pi 5 CPU 0.5B INT4 Draft (`draft_05b_cpu.log`)

- **Exported weights:** [export_draft_05b_int4.cpp](file:///home/stevef/dev/littlebit.axcl/benchmarks/m60/export_draft_05b_int4.cpp) → `models/cpu_draft_05b_int4/` (`309,011,968` bytes / `294.70 MiB`, block-32 symmetric INT4 + FP32 norms/biases; mean relative weight RMSE `0.0990–0.1104`), reusing existing mmap'd BF16 embeddings.
- **Source & log:** [bench_draft_05b_cpu.cpp](file:///home/stevef/dev/littlebit.axcl/benchmarks/m60/bench_draft_05b_cpu.cpp), [draft_05b_cpu.log](file:///home/stevef/dev/littlebit.axcl/benchmarks/m60/draft_05b_cpu.log)
- **Coherency test (`add_numbers`, 39 prompt tokens):** generated `73594 12669 198 750 912 32964 2877 11 293 982 262 470 264 488 293 198 73594` → decoded: ```` ```python\ndef add_numbers(a, b):\n    return a + b\n``` ```` (`17/17` tokens before EOS match the 14B M59C reference).

| Threads | Prefill 39 (`ms`) | Full Decode (`ms/tok`) | Full Speed (`tok/s`) | Cache-Only (`ms/tok`) | 3-Tok Burst (`2full+1co` / `3full`) |
|---:|---:|---:|---:|---:|---:|
| **2** | 588.718 | **28.446** | **35.154** | **21.729** | **78.622 ms** / 85.339 ms |
| 4 | 396.917 | 29.648 | 33.729 | 22.950 | 82.245 ms / 88.943 ms |

- **Memory & NPU impact:** `VmRSS = VmHWM = 360,512 kB` (`352.1 MiB`), **`0 MiB` AX8850 CMM** (`axcl-smi` stayed at `18 MiB` idle).
- At `35.15 tok/s` on CPU alone, the Pi 5 CPU draft is faster than the NPU-resident 0.5B draft (`30.06 tok/s` / `33.27 ms` in M44B) while freeing `~400–512 MiB` of CMM.

---

## Step 3 — Measured: Native C++ 1K 14B Hybrid (`native_14b_t2.log`, `native_14b_t4.log`)

- **Source & logs:** [native_14b_hybrid.cpp](file:///home/stevef/dev/littlebit.axcl/benchmarks/m60/native_14b_hybrid.cpp), [native_14b_t2.log](file:///home/stevef/dev/littlebit.axcl/benchmarks/m60/native_14b_t2.log), [native_14b_t4.log](file:///home/stevef/dev/littlebit.axcl/benchmarks/m60/native_14b_t4.log)
- **Correctness:** `EXACT_M59C_MATCH=PASS` (all 18 tokens `[73594, 12669, ..., 151645]` identical to M59C), `RESET_REPRO_MATCH=PASS`.
- **CMM & thermal telemetry:** live peak CMM `6,660 MiB / 7,040 MiB`; post-T2 and post-T4 cleanup returned to **`18 MiB`** idle CMM (`48°C` / `49°C`); `vcgencmd get_throttled=0x50000` (historical flags only, `0x0` active).

| Threads | `add_numbers` TTFT / Decode | `lru_cache` TTFT (43 tok) | Warm Decode (`ms/tok`) | Decode (`tok/s`) |
|---:|---:|---:|---:|---:|
| **2** | `6.103 s` / `1.963 tok/s` | `5.141 s` | **513.957** | **1.946** |
| 4 | `6.350 s` / `1.929 tok/s` | `5.393 s` | 518.005 | 1.930 |

Phase breakdown (`threads=2`, 32 warm decode steps):
- `npu_exec` (42 layers): **`370.873 ms`** (`8.830 ms/layer`)
- `kv_d2d` (42 layers): **`11.133 ms`** (down from `70.87 ms` in Python)
- `h2d` + `d2h`: **`2.639 + 0.190 = 2.829 ms`** (down from `27.04 + 8.42 = 35.46 ms` in Python)
- `cpu_attn` + `cpu_mlp` (6 layers): **`21.839 + 68.423 = 90.262 ms`**
- `cpu_head`: **`38.847 ms`**
- Sum of phases: `513.944 ms` vs `513.957 ms` wall (**`0.013 ms/tok` orchestration overhead**).

---

## Step 4 — Estimated: Option A `m4` Speculative Cycle Budget (NOT YET MEASURED)

Combining **measured** Step 1 (`threads=4` batch-4 tail & head), **measured** Step 2 (`threads=2` CPU 0.5B draft, `~92 ms/cycle` avg under M41E deferred-last-proposal scheduling), and **measured M51B-D** width-4 NPU execution (`8.833 ms/layer` at cap 512) + estimated native IO/D2D (`25–30 ms` using shared buffers & contiguous KV commit):

| Layer Split (NPU + CPU) | Est. Context Fit | NPU Verify (`ms`) | CPU Tail b4 (`ms`, `pos=64` / `512`) | CPU Head b4 (`ms`) | CPU Draft (`ms`) | Cycle Total (`ms`, `pos=64` / `512`) | Est. Speed at 3.05–3.50 tok/cycle |
|---|---|---:|---:|---:|---:|---:|---:|
| `40 NPU + 8 CPU` | ~2K `m4` (est.) | ~383.3 | 178.8 / 272.8 | 55.9 | ~92.0 | **~710 / ~804** | **~4.30–4.93** / ~3.79–4.35 tok/s |
| `38 NPU + 10 CPU` | ~4K `m4` (est.) | ~363.7 | 223.5 / 341.0 | 55.9 | ~92.0 | **~735 / ~853** | **~4.15–4.76** / ~3.58–4.10 tok/s |
| `34 NPU + 14 CPU` | 8K `m4` (~6,691 MiB CMM est.) | ~325.3 | 312.9 / 477.5 | 55.9 | ~92.0 | **~786 / ~951** | **~3.88–4.45** / ~3.21–3.68 tok/s |

Caveats on the estimate:
- Acceptance rate between the INT4 0.5B CPU draft and INT4/S4 14B target has **not** been measured on coding prompts yet (3.05 tok/cycle is the M40/M41E 7B rate; 3.50 is an upper illustrative value).
- Actual CMM usage of a `2K`/`4K` `m4` 14B AXModel layer has **not** been measured yet (M51B measured `196.25 MiB/layer` at 8K `m4`, `158 MiB/layer` at 1K `p128`).
- CPU GQA attention at `pos=512` is currently scalar and unthreaded (`+70.5 ms` at 6 layers); vectorizing it with NEON + OpenMP should pull the `pos=512` cycle time closer to `pos=64`.

---

## Recommendation

**GO for staged validation before any full 40-layer `parallel 2` build:**
1. **Zero-compile on OMEN/Pi:** Measure actual **0.5B INT4 → 14B acceptance rate** on your coding prompts (teacher-forced or offline trace) and vectorize CPU GQA attention with NEON + OpenMP.
2. **Tiny approved CMM probe (1–2 layers only, Pulsar2 `parallel 2`):** Compile just 1–2 layers of 14B `m4` at `kv_cache_len=2047` and `4095` to measure exact per-layer CMM residency and width-4 NPU latency before deciding between a `40+8` (`2K`) or `38+10` (`4K`) full build.
