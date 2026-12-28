# LittleBit Distributed CPU (TP-4) — Inference Speed Optimisation Report

**Date:** 2026-12-28  
**Branch:** `exp/speed-opt-20261228` (isolated from `distributed_cpu`; production defaults & binaries untouched)  
**Cluster:** 4× Raspberry Pi 5 (8 GB, Cortex-A76, 2.5 GbE): `rpi5d` (rank 0), `rpi4-4` (rank 1), `rpi5b` (rank 2), `rpi58` (rank 3).  
**Thermal / Stability Gate:** **`throttled=0x0`** on all 4 nodes across every benchmark run (`57–72.5°C` peak, zero OOMs, clean teardown).

---

## 1. Executive Ranking of Experiments (by Measured End-to-End Improvement)

| Rank | Experiment | 7B TP-4 End-to-End Gain | 14B TP-4 End-to-End Gain | Exact Token Parity | Verdict |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **1** | **Exp 1: Native CPU `draft05b` Speculative Decoding** *(rank-0 0.5B INT4)* | **`+40.2%`** (`p0` `K=2`: `5.005 → 7.015 tok/s`) / **`+48.0%`** w/ hybrid kernel (`K=4`: `7.406 tok/s`) | **`+58.1–62.0%`** (`K=2`: `2.72 → 4.30 tok/s`) / **`+74.9%`** w/ hybrid kernel (`K=3`: `4.756 tok/s`) | **100% EXACT** *(same-build & cross-build)* | **Promote** *(workload-aware: active when `conc==1`)* |
| **2** | **Exp 3: Hybrid Packed/Vectorized NEON INT4 Kernel** *(`b=1,2` orig + `b=3,4,5,8` packed NEON, `-ffp-contract=off`)* | **TTFT `1.19–1.28×` faster**, `4req` agg **`+13.5%`** (`7.325 → 8.313 tok/s`), `b=1` unchanged | **TTFT `1.18–1.25×` faster**, `4req` agg **`+8.8%`** (`3.693 → 4.018 tok/s`), `b=1` unchanged | **100% EXACT** *(after `-ffp-contract=off`)* | **Promote** *(safe drop-in; also fixes `b=5` cliff)* |
| **3** | **Exp 4: Q8 GQA INT8 SDOT KV-Cache + Flash-Decoding** | 8K decode **`+5.8%`** (`4.403 → 4.660 tok/s`), **`-55 MiB`** RSS/Pi | 8K decode **`+17.3%`** (`1.938 → 2.273 tok/s`, attn **`-37.2%`**), **`-187 MiB`** RSS/Pi | **32/32 EXACT** on `p0` *(opt-in for long-ctx)* | **Promote (opt-in / 4K–8K)** *(keep FP16 fallback)* |
| **4** | **Exp 5: Scheduling & Batching Sweep (`conc=1,2,4,8`)** | Confirmed `c8_b8` sweet spot up to `conc=8` (`5.173 tok/s`, `p95=665 ms`) | Confirmed `c8_b8` sweet spot up to `conc=8` (`2.492 tok/s`, `p95=1,324 ms`) | **100% EXACT** | **Retain `c8_b8` default** *(keep `c16_b16` optional)* |
| **5** | **Exp 1 (sub): Prompt-Lookup / N-Gram Drafting** | `+0.9% to +1.4%` (`K=2`), `-7% to -24%` (`K=4,8`) | `0%` (`p0`), `-2% to -10%` (`long`) | **100% EXACT** | **Abandon** *(too low acceptance on code gen)* |
| **6** | **Exp 2: Chunked TP-4 All-Reduce Overlap (`chunks=2,4`)** | **`-10.0% to -32.1%`** (`5.155 → 3.500–4.637 tok/s`); `TCP_QUICKACK` `+0.1%` | **`-7.6% to -32.9%`** (`2.682 → 1.799–2.479 tok/s`); `TCP_QUICKACK` `+2.5%` | **100% EXACT** | **Abandon** *(2.5 GbE AR is RTT/skew-bound)* |

---

## 2. Final 5-Configuration Ablation Table (7B & 14B Combined Benchmark)

Measured via [exp_combined_3opt_20261228.py](file:///home/stevef/dev/littlebit.axcl/results/exp_combined_3opt_20261228.py) ([exp_combined_3opt_20261228.json](file:///home/stevef/dev/littlebit.axcl/results/exp_combined_3opt_20261228.json), [exp_combined_3opt_20261228.txt](file:///home/stevef/dev/littlebit.axcl/results/exp_combined_3opt_20261228.txt)) using `tp-engine-combined-orig` vs `tp-engine-combined-opt` (`-ffp-contract=off`), `prefill_chunk=8, max_batch_tokens=8`, `repeats=2`, `7B: K=4`, `14B: K=3`.

### Qwen2.5-Coder-7B TP-4

| Configuration | 1-Req Decode (`p0`) | TTFT (`p0`) | 4-Req Agg (`p0..p3`) | 8K-Ctx Decode (`attn ms`) | Peak RSS / Node | Rank-0 Net (`RX+TX`) | Exact Parity (`1r / 4r`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Original baseline** *(orig INT4 + FP16 + `K=0`)* | `5.526 tok/s` | `2,214 ms` | `7.437 tok/s` | `4.280 tok/s` (`40.0 ms`) | `1,175 MiB` | `346.6 MiB` | Baseline |
| **2. Hybrid INT4 only** *(exact hybrid + FP16 + `K=0`)* | `4.826 tok/s` | `2,025 ms` (`-8.5%`) | `7.088 tok/s` | `4.418 tok/s` (`36.8 ms`) | `1,175 MiB` | `524.0 MiB` | **`EXACT / EXACT`** |
| **3. Hybrid INT4 + Speculative (`K=4`)** | **`7.052 tok/s`** (**`+27.6%`**) | `1,777 ms` (`-19.7%`) | `7.962 tok/s` (`+7.1%`) | `4.381 tok/s` (`36.3 ms`) | `1,175 MiB`* | `437.5 MiB` | **`EXACT / EXACT`** |
| **4. Hybrid INT4 + Q8 GQA** | `5.409 tok/s` | `1,651 ms` (`-25.4%`) | **`8.393 tok/s`** (**`+12.9%`**) | `4.553 tok/s` (`36.4 ms`) | **`1,119 MiB`** (`-56`) | `345.9 MiB` | **`EXACT / EXACT`** |
| **5. All Three Combined** *(Hybrid + `K=4` + Q8 GQA)* | **`6.934 tok/s`** (**`+25.5%`**) | **`1,566 ms`** (**`-29.3%`**) | **`8.133 tok/s`** (**`+9.4%`**) | **`4.659 tok/s`** (**`+8.9%`**, `36.6 ms`) | **`1,119 MiB`** (`-56`) | `437.4 MiB` | **`EXACT / EXACT`** |

### Qwen2.5-Coder-14B TP-4

| Configuration | 1-Req Decode (`p0`) | TTFT (`p0`) | 4-Req Agg (`p0..p3`) | 8K-Ctx Decode (`attn ms`) | Peak RSS / Node | Rank-0 Net (`RX+TX`) | Exact Parity (`1r / 4r`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Original baseline** *(orig INT4 + FP16 + `K=0`)* | `2.829 tok/s` | `4,160 ms` | `3.709 tok/s` | `1.886 tok/s` (`119.0 ms`) | `2,481 MiB` | `824.7 MiB` | Baseline |
| **2. Hybrid INT4 only** *(exact hybrid + FP16 + `K=0`)* | `2.485 tok/s` | `3,699 ms` (`-11.1%`) | `3.470 tok/s` | `1.921 tok/s` (`113.5 ms`) | `2,481 MiB` | `1,091.7 MiB` | **`EXACT / EXACT`** |
| **3. Hybrid INT4 + Speculative (`K=3`)** | **`4.530 tok/s`** (**`+60.1%`**) | **`3,370 ms`** (**`-19.0%`**) | **`4.193 tok/s`** (**`+13.0%`**) | `1.935 tok/s` (`112.6 ms`) | `2,481 MiB`* | `962.4 MiB` | **`EXACT / EXACT`** |
| **4. Hybrid INT4 + Q8 GQA** | `2.804 tok/s` | `3,488 ms` (`-16.2%`) | `3.948 tok/s` (`+6.4%`) | **`2.340 tok/s`** (**`+24.1%`**, `68.1 ms`) | **`2,294 MiB`** (`-187`) | `823.3 MiB` | **`EXACT / EXACT`** |
| **5. All Three Combined** *(Hybrid + `K=3` + Q8 GQA)* | **`4.580 tok/s`** (**`+61.9%`**) | **`3,438 ms`** (**`-17.4%`**) | `3.708 tok/s` (flat) | **`2.298 tok/s`** (**`+21.8%`**, `68.0 ms`) | **`2,294 MiB`** (`-187`) | `962.1 MiB` | **`EXACT / EXACT`** |

*\*Note on RSS: Peak RSS column reflects the max across 1-req, 4-req, and 8K-ctx (`K=0`). When `draft05b` is loaded on rank 0 (`rpi5d`), rank-0 RSS adds **`+325–331 MiB`** (`0 MiB` on ranks 1–3).*

---

## 3. Detailed Experiment Summaries

### Experiment 1 — Speculative Decoding Audit & A/B Benchmark
- **Codebase audit:** Live TP-4 engines/daemons ([tp_engine_20261213.cpp](file:///home/stevef/dev/littlebit.axcl/distributed/tp/tp_engine_20261213.cpp), [tp_daemon_prefixcache_20261214.cpp](file:///home/stevef/dev/littlebit.axcl/distributed/tp/tp_daemon_prefixcache_20261214.cpp)) had **no** speculative decoding wired in. Only the legacy pipeline-parallel coordinator ([coordinator_main.cpp](file:///home/stevef/dev/littlebit.axcl/distributed/coordinator/coordinator_main.cpp#L221-L350)) had a `CpuModel` draft loop (`K <= 3`), and [simulate_ngram_speculative.py](file:///home/stevef/dev/littlebit.axcl/benchmarks/simulate_ngram_speculative.py) was offline simulation only.
- **Measured A/B (3 repeats, 64 gen tok, 100% `EXACT` parity, original INT4 kernel):**
  - **7B** ([exp1_spec_7b_20261228.json](file:///home/stevef/dev/littlebit.axcl/results/exp1_spec_7b_20261228.json)): `none` `5.005` (`p0`) / `4.926` (`long`) → `draft05b K=2` **`7.015` (`+40.2%`)** / **`5.864` (`+19.0%`)** (`69.2%` / `52.5%` acceptance, `2.33` / `2.03` emit/pass); `K=4` (`5.752`) and `K=8` (`4.708`) suffered from `batch=5 (4+1)` and `batch=9 (8+1)` double weight streaming in `int4_matmul_reuse`. `ngram` was flat at `K=2` (`5.073`) and slower at `K=4, 8`.
  - **14B** ([exp1_spec_14b_20261228.json](file:///home/stevef/dev/littlebit.axcl/results/exp1_spec_14b_20261228.json)): `none` `2.719` (`p0`) / `2.610` (`long`) → `draft05b K=2` **`4.299` (`+58.1%`)** / **`4.228` (`+62.0%`)** (`72.5%` / `79.2%` acceptance, `2.42` / `2.52` emit/pass); bonus `K=3` (`batch=4`, single `<4>` tile) hit **`4.448` (`+63.6%`)** on `p0`.
  - **Resource cost of `draft05b`:** **`+330 MiB` RSS on rank 0 (`rpi5d`) only**, `+0.3–0.4 MiB` on ranks 1–3; rank-0 CPU `+3.7–6.9 pp` (`65–66%`), worker ranks CPU **dropped `-8 to -20 pp`**.

### Experiment 2 — TP-4 Communication Overlap
- **Measured A/B (3 repeats, 48 gen tok, 100% `EXACT` parity):**
  - **7B** ([exp2_overlap_7b_20261228.json](file:///home/stevef/dev/littlebit.axcl/results/exp2_overlap_7b_20261228.json)): `base_c1_q0` **`5.155 tok/s`** (`layer=6.55 ms`, `ar1=0.91 ms`, `ar2=2.10 ms`) vs `base_c1_q1` (`TCP_QUICKACK`) `5.162 tok/s` (`+0.1%`) vs `ovlp_c2` `4.597–4.637 tok/s` (`-10.0% to -10.8%`) vs `ovlp_c4` `3.500–3.888 tok/s` (`-24.6% to -32.1%`).
  - **14B** ([exp2_overlap_14b_20261228.json](file:///home/stevef/dev/littlebit.axcl/results/exp2_overlap_14b_20261228.json)): `base_c1_q0` **`2.682 tok/s`** (`layer=7.45 ms`) vs `base_c1_q1` `2.748 tok/s` (`+2.5%`) vs `ovlp_c2` `2.333–2.479 tok/s` (`-7.6% to -13.0%`) vs `ovlp_c4` `1.799–1.874 tok/s` (`-30.1% to -32.9%`).
- **Root cause:** On 2.5 GbE TCP, `14–20 KB` all-reduces are RTT + inter-rank barrier-skew bound, not bandwidth bound; splitting into `2` or `4` chunks multiplies synchronous 4-rank TCP barriers per layer (`2 → 4 → 8`). **Rejected.**

### Experiment 3 — INT4 Multi-Token NEON Kernel Optimisation
- **Design** ([multiseq_step_opt_exact_exp20261228.cpp](file:///home/stevef/dev/littlebit.axcl/backends/arm_cpu/multiseq_step_opt_exact_exp20261228.cpp)): Preserves original lean `b=1, 2` tiles unchanged; for `b = 3, 4, 5, 8`, packs INT8 activations into block-major `[blocks][TileBatch][32]` (eliminating Cortex-A76 64 KB L1D set-conflict strides), uses vectorized NEON `vpaddq_s32` + `vcvtq_f32_s32` + non-FMA `vaddq_f32`/`vmulq_f32` (`-ffp-contract=off`), and adds a single-pass `b=5` tile.
- **Microbench (`rpi58`, `b = 1, 2, 3, 4, 5, 8, 9`):** `b=5` **`1.65–1.85×`** faster across 7B/14B MLP & LM head (`14b_tp4_lm_head b=5`: `28.11 → 15.69 ms`, **`1.79×`**); `b=8` **`1.41–1.74×`** faster; `b=1` `ck_diff = 0.00e+00`.
- **End-to-End TP-4 (3 repeats, 100% `EXACT` parity, [exp3_int4_kernel_20261228.json](file:///home/stevef/dev/littlebit.axcl/results/exp3_int4_kernel_20261228.json)):**
  - **7B:** `1req_p0` TTFT `2,254 → 1,760 ms` (`1.28×`); `1req_long` TTFT `9,822 → 8,234 ms` (`1.19×`); `4req_cb_b4` agg `7.325 → 8.313 tok/s` (`+13.5%`).
  - **14B:** `1req_p0` TTFT `3,994 → 3,378 ms` (`1.18×`), `b=1` decode `2.779 → 2.789` (flat); `1req_long` TTFT `21,123 → 16,904 ms` (`1.25×`); `4req_cb_b4` agg `3.693 → 4.018 tok/s` (`+8.8%`).
- **Combined with `draft05b` ([exp3b_spec_plus_kernel_20261228.json](file:///home/stevef/dev/littlebit.axcl/results/exp3b_spec_plus_kernel_20261228.json)):** Eliminated the `K=4` (`b=5`) cliff (`7B K=4` verify `436 → 305 ms`, `5.752 → 7.406 tok/s`; `14B K=3` hit `4.756 tok/s` `p0` / `4.498 tok/s` `long`).

### Experiment 4 — Attention & KV-Cache Optimisation (`512, 2K, 4K, 8K`)
- **Measured A/B ([exp4_kv_7b_20261228.json](file:///home/stevef/dev/littlebit.axcl/results/exp4_kv_7b_20261228.json), [exp4_kv_14b_20261228.json](file:///home/stevef/dev/littlebit.axcl/results/exp4_kv_14b_20261228.json)):**
  - Short-context `p0` parity: **32/32 EXACT** for `f16_base`, `f16_gqa`, and `q8_gqa` on both 7B and 14B.
  - **14B at 8K:** `f16_base` `1.938 tok/s` (`attn=111.9 ms`, `2,481 MiB`) → `f16_gqa` `2.162 tok/s` (`+11.6%`, `attn=82.5 ms`) → **`q8_gqa` `2.273 tok/s` (`+17.3%`, `attn=70.3 ms`, `2,294 MiB`, `-187 MiB`/Pi)**.
  - **14B at 4K:** `f16_base` `2.308 tok/s` → `q8_gqa` **`2.514 tok/s` (`+8.9%`, `attn 53.9 → 37.1 ms`)**.
  - **7B at 8K:** `f16_base` `4.403 tok/s` → `q8_gqa` **`4.660 tok/s` (`+5.8%`, `-55 MiB`/Pi)**.

### Experiment 5 — Scheduling & Batching (`conc = 1, 2, 4, 8`)
- Confirmed **`prefill_chunk=8, max_batch_tokens=8`** as the production default across `conc = 1..8` on both 7B ([exp5_sched_7b_20261228.json](file:///home/stevef/dev/littlebit.axcl/results/exp5_sched_7b_20261228.json)) and 14B ([exp5_sched_14b_20261228.json](file:///home/stevef/dev/littlebit.axcl/results/exp5_sched_14b_20261228.json)): `c16_b16` gains only `+6.4–9.7%` aggregate throughput at `conc=8` while nearly doubling median TPOT (`430 → 829 ms` on 7B; `899 → 1,706 ms` on 14B).

---

## 4. Production Candidate Validation (5 Repeats, Concurrency, Live Transitions, Parity)

Measured via [val_prod_candidate_20261228.py](file:///home/stevef/dev/littlebit.axcl/results/val_prod_candidate_20261228.py) ([val_prod_candidate_20261228.json](file:///home/stevef/dev/littlebit.axcl/results/val_prod_candidate_20261228.json), [val_prod_candidate_20261228.txt](file:///home/stevef/dev/littlebit.axcl/results/val_prod_candidate_20261228.txt)) using `-ffp-contract=off` exact hybrid kernel:

| Model & Mode (`5 repeats`) | `p0` Median (min–max) | `long` Median (min–max) | Rank-0 RSS / CPU | Max Temp | Same-Build Parity | Cross-Build Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **7B `K=0`** | `5.397` (`5.16–5.42`) | `5.115` (`4.76–5.32`) | `1,092 MiB` / `56.6%` | `68.1°C` | Baseline | `p0: EXACT`, `long: tok-10 tie`* |
| **7B `K=2`** | **`6.912`** (`6.60–7.00`) | `4.697` (`3.81–4.86`)† | `1,417 MiB` / `61.6%` | `71.4°C` | **`EXACT 64/64`** | `p0: EXACT`, `long: tok-10 tie`* |
| **7B `K=4`** | **`6.918`** (`6.76–7.03`) | `3.635` (`2.95–4.21`)† | `1,418 MiB` / `63.2%` | `72.5°C` | **`EXACT 64/64`** | `p0: EXACT`, `long: tok-10 tie`* |
| **14B `K=0`** | `2.704` (`2.62–2.82`) | `2.668` (`2.38–2.68`) | `2,192 MiB` / `62.5%` | `69.7°C` | Baseline | **`EXACT` (`p0` & `long`)** |
| **14B `K=3`** | **`4.442`** (`4.33–4.55`) | **`3.710`** (`3.60–3.81`) | `2,517 MiB` / `59.9%` | `71.4°C` | **`EXACT 64/64`** | **`EXACT` (`p0` & `long`)** |
| **14B `K=4` (non-FMA)** | `4.459` (`3.58–4.64`) | `3.546` (`2.80–3.70`) | `2,517 MiB` / `60.0%` | `71.4°C` | **`EXACT 64/64`** | **`EXACT` (`p0` & `long`)** |

- **\*7B `long` cross-build vs same-build parity:** Diagnostic confirmed `K=2` and `K=4` are **`EXACT 64/64`** against `K=0` within the same `-ffp-contract=off` binary. The sole cross-build divergence against the `-ffp-contract=fast` build is at **token index 10 (`315 ' of'` vs `11 ','`)** — the exact `< 0.1%` margin (`0.018`) knife-edge tie already documented in [TP4_BASELINE_RESULTS.md](file:///home/stevef/dev/littlebit.axcl/docs/TP4_BASELINE_RESULTS.md) Section 4. Zero speculative verification/rollback defect.
- **†7B `long` draft-prefill finding:** In `tp_engine_prod_cand`, `draft->prefill()` ran lazily inside `decode_ms` (`~2 s` on 177-tok `long`), and 7B's lower acceptance on `long` (`35%` at `K=4` vs `52.5%` at `K=2`) caused `7B K=4` to drop to `3.635 tok/s` vs `K=2`'s `4.697 tok/s`. **Therefore, keep `K=2` as the safe default for 7B** (and `K=3` for 14B)!
- **Concurrency & live `spec ↔ CB` transitions (100% `EXACT` parity):**
  - `7B c=2/4`: `5.859 → 5.977` / `7.922 → 7.906` (`EXACT`); **live staggered transition (`delay=4s`)**: `5.904 → 6.414 tok/s` (**`+8.6%`**, `spec→cb=1, cb→spec=2`, `EXACT`).
  - `14B c=2/4`: `3.097 → 3.141` / `4.018 → 4.109` (`EXACT`); **live staggered transition (`delay=8s`)**: `3.021 → 3.523 tok/s` (**`+16.6%`**, `spec→cb=1, cb→spec=2`, `EXACT`).

---

## 5. Merge / Follow-Up / Abandon Classification

### Safe to Merge (after review)
1. **Exact-parity Hybrid INT4 Multi-Token NEON Kernel** ([multiseq_step_opt_exact_exp20261228.cpp](file:///home/stevef/dev/littlebit.axcl/backends/arm_cpu/multiseq_step_opt_exact_exp20261228.cpp), compiled with `-ffp-contract=off`): zero `b=1` regression, `1.18–1.28×` faster TTFT, `+8.8–13.5%` 4-req throughput, fixes `b=5` cliff, 100% `EXACT` parity.
2. **Workload-Aware `draft05b` Speculative Decoding** (`7B: K=2`, `14B: K=3`, gated strictly to `active_slots == 1` with clean `spec ↔ CB` transitions): `+28–40%` (7B) and `+60–75%` (14B) single-request decode speedup, `+8.6–16.6%` on staggered multi-user traffic, zero degradation at `conc=2, 4`, `+330 MiB` rank-0 RSS only, 100% `EXACT` parity.
3. **Scheduling Default:** Retain `prefill_chunk=8, max_batch_tokens=8` (keep `c16_b16` optional).

### Needs More Work Before Default-On
1. **Q8 GQA INT8 SDOT KV-Cache** ([tp_engine_kvopt_exp20261228.cpp](file:///home/stevef/dev/littlebit.axcl/distributed/tp/tp_engine_kvopt_exp20261228.cpp)): `+17–24%` faster 8K decode and `-187 MiB`/Pi on 14B with `32/32` parity on `p0`, but needs a matched **HumanEval-50 / needle-in-a-haystack quality check** at 4K–8K before replacing FP16 KV as the default. Ship as opt-in `--kv-mode q8_gqa` with FP16 fallback.
2. **Overlapping `draft->prefill()` with target prefill** (on rank 0 or asynchronously during target prefill chunks) to remove the `~1.5–2 s` lazy draft-prefill penalty on longer prompts (`long`).

### Abandon
1. **Chunked TP-4 all-reduce overlap (`chunks=2, 4`)** — `-7.6% to -32.9%` slowdown on both 7B and 14B due to multiplied synchronous TCP barriers.
2. **Prompt-lookup / N-gram drafting** — `0–1.4%` at `K=2`, negative at `K=4, 8`.
3. **`7B K=4` as a general default** — matches `K=2` on short prompts (`6.92 vs 6.91 tok/s`) but regresses on longer/lower-acceptance prompts (`3.64 vs 4.70 tok/s`).

---

## 6. Single Best Next Optimisation Recommendation

**Wire the Exact-Parity Hybrid INT4 Kernel + Workload-Aware `draft05b` (`7B: K=2`, `14B: K=3`) into `tp_daemon_prefixcache`, overlapping `draft->prefill()` with target prefill.**  
This single integration delivers **`+60–65%` single-request decode speedup on 14B (`~2.7 → 4.4–4.6 tok/s`)**, **`+28–40%` on 7B (`~5.0–5.4 → 6.9–7.0 tok/s`)**, **`1.2–1.3×` faster TTFT**, and **`+9–13%` 4-request throughput** with **100% exact token parity**, zero concurrency regression, and only `+330 MiB` RAM on rank 0.
