# Reproducible TP-4 Baseline & Measured Results

All numbers below are **measured** on the four-Pi 5 (8 GB) 2.5 GbE cluster using greedy decoding (`temperature=0`, no draft model). Raw logs are preserved untouched in `results/`.

## 1. 14B TP-4 & 7B TP-4 Core Concurrency (512 Context, `chunk=16`, FP32 KV)

| Model & Scenario | Reqs | Prefill / TTFT | Median TPOT | Single-User Decode | Aggregate tok/s | Peak RSS / Pi | Parity vs Reference | Raw Log |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **14B TP-4 `1req_p0`** (34 tok) | 1 | `3.58 s` | `310.7 ms` | **`3.169 tok/s`** | `2.395` | `2,146 MiB` | **EXACT 32/32** | [cpu14b_tp4_bench_20261213.txt](../results/cpu14b_tp4_bench_20261213.txt) |
| **14B TP-4 `1req_long`** (177 tok) | 1 | `17.90 s` | `308.9 ms` | **`3.189 tok/s`** | `1.158` | `2,151 MiB` | **EXACT 32/32** | [cpu14b_tp4_bench_20261213.txt](../results/cpu14b_tp4_bench_20261213.txt) |
| **14B TP-4 `2req_cb_b2`** | 2 | `4.65–7.22 s` | `344.6–347.4 ms` | `2.44–2.88 tok/s` | **`3.555`** | `2,199 MiB` | **EXACT 32/32 ×2** | [cpu14b_tp4_bench_20261213.txt](../results/cpu14b_tp4_bench_20261213.txt) |
| **14B TP-4 `4req_cb_b4`** | 4 | `3.12–14.80 s` | `467.8–481.7 ms` | `1.37–2.24 tok/s` | **`4.472`** | `2,301 MiB` | **EXACT 32/32 ×4** | [cpu14b_tp4_bench_20261213.txt](../results/cpu14b_tp4_bench_20261213.txt) |
| **7B TP-4 `1req_p0`** (34 tok) | 1 | `2.69 s` | `166.1 ms` | **`5.948 tok/s`** | `4.048` | `1,080 MiB` | **EXACT 32/32** | [cpu7b_tp4_regression_20261213.txt](../results/cpu7b_tp4_regression_20261213.txt) |
| **7B TP-4 `2req_cb_b2`** | 2 | `2.29–3.56 s` | `182.9–185.3 ms` | `4.61–5.38 tok/s` | **`6.864`** | `1,097 MiB` | **EXACT 32/32 ×2** | [cpu7b_tp4_regression_20261213.txt](../results/cpu7b_tp4_regression_20261213.txt) |
| **7B TP-4 `4req_cb_b4`** | 4 | `1.55–7.24 s` | `232.2–254.1 ms` | `2.72–4.34 tok/s` | **`8.898`** | `1,130 MiB` | **EXACT 32/32 ×4** | [cpu7b_tp4_regression_20261213.txt](../results/cpu7b_tp4_regression_20261213.txt) |

*14B reference generated independently on OMEN x86-64 single-node (`cpu14b_omen_reference_20261213.json`): 288/288 tokens matched across all 9 streams.*

## 2. 14B TP-4 Persistent HTTP Service Acceptance & Restart

| Test | Measured Result | Direct TP-4 Baseline | HTTP Overhead | Log |
| :--- | :--- | :---: | :---: | :--- |
| **Single stream** (`p0`) | **EXACT 32/32**, TTFT `3,347 ms`, TPOT `305 ms` (`3.28 tok/s`), valid SSE + `[DONE]` | TTFT `3,579 ms`, TPOT `315.5 ms` | **< 1%** | [cpu14b_tp4_http_acceptance_20261213.txt](../results/cpu14b_tp4_http_acceptance_20261213.txt) |
| **4 simultaneous streams** (`p0..p3`) | `128` toks in `28.70 s` (**`4.460 tok/s`**), **EXACT 32/32 ×4** | `28.623 s` (`4.472 tok/s`) | **+0.27%** (`+74 ms`) | [cpu14b_tp4_http_acceptance_20261213.txt](../results/cpu14b_tp4_http_acceptance_20261213.txt) |
| **Cancellation** (prefill `/cancel` + decode disconnect) | `active=0`, `total_cancelled=2`, zero leaked KV slots | — | — | [cpu14b_tp4_http_acceptance_20261213.txt](../results/cpu14b_tp4_http_acceptance_20261213.txt) |
| **Queue saturation** (`max_queue=4`, 12 concurrent) | `200s=5`, `429s=7` (`code=queue_full` + `request_id`) | — | — | [cpu14b_tp4_http_acceptance_20261213.txt](../results/cpu14b_tp4_http_acceptance_20261213.txt) |
| **Full 4-rank restart + 2 concurrent streams** (`p0`, `p1`) | Pre-restart `p0` **EXACT 32/32** → clean stop (`CLEAN` ×4) → restart → `p0` & `p1` **BOTH EXACT 32/32** in `17.98 s` (**`3.560 tok/s`**), `active=0`, clean stop | `18.005 s` (`3.555 tok/s`) | **< 0.1%** | [cpu14b_tp4_http_restart_test_20261213.txt](../results/cpu14b_tp4_http_restart_test_20261213.txt) |

## 3. 4K & 8K Long-Context Scaling (FP16 KV-Cache + NEON GQA)

Raw log: [cpu_tp4_longctx_bench_20261213.txt](../results/cpu_tp4_longctx_bench_20261213.txt).

| Model | `max_pos` / KV | Prompt Len | Prefill tok/s | TTFT | Decode tok/s | Median TPOT | Decode Attn | Peak RSS / Pi | Peak Temp | Parity / Needle Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **7B TP-4** | `4K` / `f16` | `34` tok | `19.14` | `1.78 s` | **`6.328`** | `155.2 ms` | `0.6 ms/tok` | `1,121.6 MiB` | `54.9°C` | **EXACT 32/32** |
| **7B TP-4** | `4K` / `f16` | `3,840` tok | `18.22` | `210.8 s` | **`5.659`** | `175.7 ms` | `16.6 ms/tok` | `1,126.0 MiB` | `65.3°C` | Exact (`"ORION-4829-DELTA"`) |
| **7B TP-4** | `8K` / `f16` | `7,680` tok | `15.55` | `494.0 s` | **`5.060`** | `191.7 ms` | `32.9 ms/tok` | `1,181.8 MiB` | `65.9°C` | Exact (`"ORION-4829-DELTA"` + func def) |
| **14B TP-4** | `4K` / `f16` | `34` tok | `9.77` | `3.48 s` | **`3.146`** | `299.5 ms` | `1.4 ms/tok` | `2,290.0 MiB` | `56.5°C` | **EXACT 32/32** |
| **14B TP-4** | `4K` / `f16` | `3,840` tok | `8.38` | `458.4 s` | **`2.618`** | `364.2 ms` | `51.9 ms/tok` | `2,294.2 MiB` | `64.8°C` | Exact (`"ORION-4829-DELTA"`) |
| **14B TP-4** | `8K` / `f16` | `7,680` tok | `6.43` | `1,195.2 s` | **`2.251`** | `442.4 ms` | `105.7 ms/tok` | `2,486.5 MiB` | `66.4°C` | Exact (`"ORION-4829-DELTA"`) |

**4-Slot Memory Feasibility on 14B TP-4 (FP16 KV):**
- `max_pos=4096, slots=4`: **`2,869.5 MiB`** RSS/Pi (`throttled=0x0`, `~5.7–7.0 GiB` free).
- `max_pos=8192, slots=4`: **`3,637.6 MiB`** RSS/Pi (`throttled=0x0`, `~5.6–7.0 GiB` free).

## 4. 7B Long-Prompt Token-10 Diagnostic

Raw log: [cpu7b_token10_diag_20261213.txt](../results/cpu7b_token10_diag_20261213.txt), tool: [diag_7b_long_token10_20261213.cpp](../benchmarks/diag_7b_long_token10_20261213.cpp).

- **Observation:** On the 177-token `long` prompt, 7B TP-4 diverged from the single-stream reference at token 10 (`"...into windows"`).
- **Top-2 logits & margin at token 10:**
  - **Butterfly (`((p0+p1)+(p2+p3))`):** `315 (' of') = 18.338163` vs `11 (',') = 18.319986` (**margin = `0.018177`**, `< 0.1%`).
  - **Sequential (`(((p0+p1)+p2)+p3)`):** `11 (',') = 18.327669` vs `315 (' of') = 18.313778` (**margin = `0.013891`**).
- **Root cause verified:** Changing **only** the 4-rank FP32 reduction order to sequential on the identical TP-4 shards restores **`EXACT 32/32`** parity against the saved reference.
- **Repeatability & impact:** Repeated butterfly runs are bit-for-bit identical (`butterfly_run1 == butterfly_run2`). Choosing `' of'` vs `','` branches the remaining 21 tokens into two equally coherent Python docstrings. Butterfly reduction is retained as the TP-4 default.

## 5. Model Quality — Matched HumanEval-50 (`seed=2029`, `max_tokens=384`)

Evaluated end-to-end through the live 4-Pi TP-4 HTTP server (`concurrency=4`, `max_pos=1024`, greedy `temperature=0`, SHA256-verified `HumanEval.jsonl.gz`, `CANONICAL_SELF_TEST=50/50 PASS`) using [cpu_tp4_humaneval_20261213.py](../results/cpu_tp4_humaneval_20261213.py):

| Model (4-Pi TP-4 INT4) | HumanEval-50 `pass@1` | Truncated | Failure Breakdown | Total Wall (4-way) | End-to-End Gen tok/s | Median TTFT | Peak Temp | Raw Log & JSONL |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Qwen2.5-Coder-7B` TP-4** | **`44 / 50 (88.0%)`** *(vs `88.4%` BF16)* | `0` | `6` assertion, `0` syntax/runtime/timeout | `11m 34s` (`693.9 s`) | **`5.998 tok/s`** (`4,162` tok) | `12.55 s` | `64.2°C` | [cpu7b_tp4_humaneval50_20261213.txt](../results/cpu7b_tp4_humaneval50_20261213.txt) |
| **`Qwen2.5-Coder-14B` TP-4** | **`43 / 50 (86.0%)`** *(vs `89.6%` BF16)* | `0` | `6` assertion, `1` runtime, `0` syntax/timeout | `26m 55s` (`1,614.7 s`) | **`3.508 tok/s`** (`5,665` tok) | `24.49 s` | `64.8°C` | [cpu14b_tp4_humaneval50_20261213.txt](../results/cpu14b_tp4_humaneval50_20261213.txt) |

- **Problem overlap:** `40/50` passed by both, `3` solved only by 14B (`HumanEval/93, 121, 141`), `4` solved only by 7B (`HumanEval/54, 74, 108, 134`), `3` missed by both (`HumanEval/120, 132, 163`).
- Both models outperform the earlier single-Pi AX8850 scores (`43/50 = 86.0%` for 7B, `40/50 = 80.0%` for 14B) with zero truncations and zero throttling (`throttled=0x0`).

## 6. 32B TP-4 Bring-Up Results (`Qwen2.5-Coder-32B-Instruct`, 32.76B params)

Raw log: [cpu32b_tp4_bench_20261213.txt](../results/cpu32b_tp4_bench_20261213.txt) · Reference: [cpu32b_omen_reference_20261213.json](../results/cpu32b_omen_reference_20261213.json) · Feasibility study: [32B_FEASIBILITY_ASSESSMENT.md](32B_FEASIBILITY_ASSESSMENT.md).

| Scenario (4-Pi TP-4, FP16 KV, `slots=1`) | `max_pos` | Prompt | Prefill tok/s | TTFT | Decode tok/s | Median TPOT | Peak RSS / Pi | Peak Temp | Parity vs OMEN 32B Ref |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`32b_p0_512_f16`** *(cold)* | `512` | `34` tok | `2.09` | `16.25 s` | `1.379` | `712.0 ms` | **`4,812.5 MiB`** | `57.6°C` | `30/32` (`"start time"` vs `"starting point"`, then reconverges) |
| **`32b_short_512_f16`** | `512` | `21` tok | `3.59` | `5.86 s` | `1.313` | `687.7 ms` | **`4,812.3 MiB`** | `59.8°C` | **`EXACT 32/32`** |
| **`32b_long_512_f16`** | `512` | `177` tok | **`5.15`** | `34.37 s` | **`1.504`** | **`658.4 ms`** | **`4,817.1 MiB`** | `61.5°C` | `23/32` (identical 3 imports, then branches to `def p95(data):`) |
| **`32b_p0_4096_f16`** *(warm)* | **`4096`** | `34` tok | `3.68` | `9.24 s` | **`1.469`** | **`662.2 ms`** | **`5,036.1 MiB`** | `62.6°C` | `30/32` (identical 32/32 to `32b_p0_512_f16`) |

*Memory & parity caveats:* On the initial cold `32b_p0_512_f16` run, `rpi58` (tightest RAM node) pushed `+580 MiB` of idle background pages to swap (`swap_kib` rose to `720 MiB`); subsequent runs (`short`, `long`, and `4K` at `5,036.1 MiB` RSS) ran cleanly with no active swap thrashing and `throttled=0x0` on all 4 Pis. All startup conditions are **not** swap-free, and full reference parity is **not** claimed for 32B (`short` `32/32`, `p0` `30/32`, `long` `23/32`).

### 32B Numerical Parity Diagnostic (`results/cpu32b_parity_diagnostic_20261213.txt`)

- **Reproduced all three non-exact cases** (`p0` 512 & 4096 at step 15; `long` 512 at step 23):
  - `p0` (`512` & `4096` identical): `1191 (' start') = 30.375254` vs `5916 (' starting') = 30.302422` (**margin `0.072832`**, `0.24%`).
  - `long` (`512`): `707 (' def') = 22.209442` vs `671 (' #') = 22.111832` (**margin `0.097610`**, `0.44%`).
- **Determinism:** 100% bit-for-bit repeatable across repeated butterfly runs (`bf1 == bf2` on all cases).
- **Unresolved cross-ISA gap:** Switching collective reduction from butterfly to sequential (`(((p0+p1)+p2)+p3)`) and switching `f16` → `f32` KV shifted margins (`p0`: `0.073 → 0.096 → 0.054`; `long`: `0.098 → 0.046 → 0.053`) without flipping either argmax against the x86-64 AVX2 OMEN reference, indicating residual cross-ISA SIMD accumulation-order sensitivity across 64 layers.
- **Reduction cost:** Sequential reduction slows decode by **`3.5–5.2%`** (`+27–39 ms/tok`: `1.522 → 1.463` on `p0_512`, `1.528 → 1.474` on `p0_4096`, `1.534 → 1.454` on `long_512`) without resolving parity; butterfly remains the default.

### 32B HumanEval-50 HTTP Evaluation (`results/cpu32b_tp4_humaneval50_20261213.txt`)

- **Config:** `Qwen2.5-Coder-32B-Instruct` LittleBit INT4 TP-4 via live OpenAI HTTP server (`tp-daemon`, `max_pos=1024`, **`slots=1`, `concurrency=1`**, `prefill_chunk=16`, `max_tokens=384`, `seed=2029`, `SHA256=b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef`, `CANONICAL_SELF_TEST=50/50 PASS`).
- **Measured quality:** **`45 / 50 (90.0% pass@1)`** (`5` assertion errors: `HumanEval/54, 65, 93, 132, 163`; `0` runtime, `0` syntax, `0` timeout, `0` truncated). *(Earlier 10-problem pilot in `results/cpu32b_humaneval10_20261213.txt` scored `9/10 = 90.0%`.)*
- **Measured latency & throughput (`concurrency=1`):** `4,134` generated tokens in `4,495.2 s` (`1h 14m 55s`) → **`0.920 agg tok/s`** end-to-end; TTFT median **`32.09 s`** (mean `35.09 s`, p95 `55.64 s`); completion median **`71.77 s`** (mean `89.85 s`, p95 `202.87 s`).
- **Node health:** Live `tp-daemon` RSS `4,905–4,934 MiB`/Pi, `59.8–62.0°C` post (`71.9°C` peak mid-run on `rpi5b`), `rpi58` swap flat (`642 → 643 MiB`), `throttled=0x0`, `procs=CLEAN`.
- **Concurrency caveat:** Because this 32B run used **`concurrency=1, slots=1`** while the earlier 7B (`5.998 tok/s`) and 14B (`3.508 tok/s`) HumanEval-50 runs used **`concurrency=4, slots=4`**, throughput and latency are **not directly comparable** across those runs (only `pass@1` on the identical 50-problem greedy subset is matched).

### 32B TP-4 HTTP Concurrency Scaling (`max_pos=1024`, `slots=4`, FP32 KV, `chunk=16`)

Measured via the live OpenAI-compatible HTTP service (`server/tp14b_http_server_20261213.py` + `tp-daemon`, `32` generated tokens/request on `p0..p3`). Raw log: [cpu32b_tp4_concurrency_20261213.txt](../results/cpu32b_tp4_concurrency_20261213.txt) · Script: [cpu32b_tp4_concurrency_20261213.py](../results/cpu32b_tp4_concurrency_20261213.py).

| HTTP Concurrency | Total Gen Tokens | Wall Time | Aggregate tok/s *(incl. prefill)* | Scaling vs `conc=1` | Mean TTFT | Mean TPOT *(per-req decode)* | Max Complete | Determinism (`p0` vs `conc=1`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`conc=1`** (`p0`) | `32` | `28.16 s` | **`1.136 tok/s`** | `1.00×` | `7.71 s` | `659.6 ms` (`1.516 tok/s`) | `28.16 s` | Baseline |
| **`conc=2`** (`p0, p1`) | `64` | `36.26 s` | **`1.765 tok/s`** | **`1.55×`** | `11.57 s` | `775.2 ms` (`1.290 tok/s`) | `36.25 s` | **Bit-for-bit identical (`True`)** |
| **`conc=4`** (`p0..p3`) | `128` | `56.34 s` | **`2.272 tok/s`** | **`2.00×`** | `19.84 s` | `1,101.4 ms` (`0.908 tok/s`) | `56.33 s` | **Bit-for-bit identical (`True`)** |

*Per-node health at `slots=4, max_pos=1024` (after `conc=4`):*
- `rpi5d` (rank 0): `5,303 MiB` peak RSS, `+8 MiB` swap delta, `60.4°C`, `throttled=0x0`, `procs=CLEAN`
- `rpi58` (rank 1): `5,295 MiB` peak RSS, `+14 MiB` swap delta *(no thrashing)*, `60.4°C`, `throttled=0x0`, `procs=CLEAN`
- `rpi4-4` (rank 2): `5,296 MiB` peak RSS, `+4 MiB` swap delta, `59.3°C`, `throttled=0x0`, `procs=CLEAN`
- `rpi5b` (rank 3): `5,296 MiB` peak RSS, `+21 MiB` swap delta, `62.6°C`, `throttled=0x0`, `procs=CLEAN`

### 32B TP-4 `concurrency=4` Longer Coding Prompts & Prefill/Decode Interference (`max_pos=1024`, `slots=4`, `chunk=16`)

Measured via the live 32B HTTP service ([cpu32b_tp4_longprompt_conc4_20261213.txt](../results/cpu32b_tp4_longprompt_conc4_20261213.txt), [cpu32b_tp4_longprompt_conc4_20261213.py](../results/cpu32b_tp4_longprompt_conc4_20261213.py)):

**Workload 1 — 4 simultaneous longer coding prompts (`522–559` prompt tok each = `2,177` total, `128` gen tok each):**

| Request | Prompt Tokens | Gen Tokens | TTFT | Mean TPOT | Completion |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ring_metrics` *(1st prefill done)* | `522` | `128` | `255.1 s` | `2,355.3 ms` | `554.3 s` |
| `ttl_lru` | `545` | `128` | `368.0 s` | `1,690.2 ms` | `582.7 s` |
| `jsonl_stream` | `551` | `128` | `439.8 s` | `1,249.3 ms` | `598.4 s` |
| `rate_limiter` *(last prefill done)* | `559` | `128` | `487.1 s` | `949.6 ms` | `607.7 s` |
| **Summary** | `2,177` | `512` | Mean `387.5 s` / Max `487.1 s` | Mean `1,561.1 ms` / Max `2,355.3 ms` | `607.7 s` (**`0.843 agg tok/s`**) |

**Workload 2 — Mixed load: 2 long (`559`, `545` tok @ `t=0`) + 2 short (`34`, `38` tok @ `t=+0.5s`, `64` gen tok each):**

| Request | Prompt Tokens | Gen Tokens | TTFT | Mean TPOT | Completion |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `short_p0` *(arrived `+0.5s`)* | `34` | `64` | **`11.7 s`** | `3,324.6 ms` | `221.1 s` |
| `short_p1` *(arrived `+0.5s`)* | `38` | `64` | **`23.9 s`** | `3,350.5 ms` | `235.0 s` |
| `long_1` | `545` | `64` | `178.2 s` | `2,037.8 ms` | `306.6 s` |
| `long_0` | `559` | `64` | `280.8 s` | `746.7 ms` | `327.8 s` (**`0.781 agg tok/s`**) |

*Per-node health (end of 15.7-min run):* `rpi5d` `5,320 MiB` RSS (`-16 KiB` swap, `62.6°C`), `rpi58` `5,295 MiB` RSS (`+2 MiB` swap, `59.3°C`), `rpi4-4` `5,296 MiB` RSS (`+0.9 MiB` swap, `58.7°C`), `rpi5b` `5,296 MiB` RSS (`+2 MiB` swap, `63.1°C`); **`throttled=0x0`**, **`procs=CLEAN`** on all four Pis.

*Bottleneck diagnosis:* This is **long-prompt prefill interfering with active decode**, **not** a KV-cache or memory-capacity bottleneck. RAM stayed flat at `5.30–5.32 GiB`/Pi with near-zero swap delta (`≤ +2 MiB`), while interleaving `chunk=16` prefill steps for ~550-token prompts stretched active decode TPOT to `2.36–3.35 s/tok` (dropping back to `747–950 ms/tok` once prefill completed).

### Controlled 7B / 14B / 32B `prefill_chunk` Sweep (`16` vs `8` vs `4`) & Recommended Defaults

- **Configuration (held constant across all 9 runs):** 4× Raspberry Pi 5 (8 GB, 2.5 GbE), LittleBit INT4 TP-4, live OpenAI HTTP server (`tp-daemon`), `max_slots=4`, `concurrency=4`, `max_pos=1024`, FP32 KV-cache, SRPF policy, greedy decoding (`temperature=0`), `--max-batch-tokens = prefill_chunk`, queue wait `0.0 ms`.
- **Workloads (identical prompt text and arrival timing within and across models):**
  - **`W1_4long`:** 4 simultaneous coding prompts (`rate_limiter` 559 tok, `ttl_lru` 545 tok, `jsonl_stream` 551 tok, `ring_metrics` 522 tok = `2,177` prompt tok), `128` generated tokens each (`512` total).
  - **`W2_mixed`:** 2 long coding prompts (`559`, `545` tok) at `t=0` + 2 short interactive prompts (`short_p0` 34 tok, `short_p1` 38 tok) arriving at `t=+500 ms`, `64` generated tokens each (`256` total).
- **Raw artifacts:** [cpu7b_prefill_chunk_sweep_20261214.txt](../results/cpu7b_prefill_chunk_sweep_20261214.txt) / `.jsonl`, [cpu14b_prefill_chunk_sweep_20261214.txt](../results/cpu14b_prefill_chunk_sweep_20261214.txt) / `.jsonl`, [cpu32b_prefill_chunk_sweep_20261213.txt](../results/cpu32b_prefill_chunk_sweep_20261213.txt) / `.jsonl`; scripts: [cpu_tp4_prefill_chunk_sweep_20261214.py](../results/cpu_tp4_prefill_chunk_sweep_20261214.py), [cpu32b_prefill_chunk_sweep_20261213.py](../results/cpu32b_prefill_chunk_sweep_20261213.py).

**Workload 1 (`W1_4long` — 4 simultaneous ~522–559 tok prompts, 128 gen tok each):**

| Model | Chunk | Agg tok/s *(vs `16`)* | Wall Time | Mean / Max TTFT | Mean TPOT | Max p95 TPOT *(vs `16`)* | Decode TPOT *During Prefill* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **7B TP-4** | `16` | `3.319` *(base)* | `154.2 s` | `98.3 s` / `123.5 s` | `394.8 ms` | `957.8 ms` *(base)* | `902–919 ms` |
| **7B TP-4** | **`8`** | **`3.103`** (`-6.5%`) | `165.0 s` | `108.5 s` / `138.4 s` | `339.0 ms` | **`503.9 ms`** (**`-47.4%`**) | **`464–512 ms`** |
| **7B TP-4** | `4` | `2.779` (`-16.3%`) | `184.2 s` | `125.0 s` / `160.0 s` | `240.4 ms` | `309.1 ms` (`-67.7%`) | `263–271 ms` |
| **14B TP-4** | `16` | `1.580` *(base)* | `324.0 s` | `206.9 s` / `260.7 s` | `829.3 ms` | `2,029.2 ms` *(base)* | `1,925–1,974 ms` |
| **14B TP-4** | **`8`** | **`1.535`** (`-2.8%`) | `333.5 s` | `219.2 s` / `279.1 s` | `683.7 ms` | **`1,059.7 ms`** (**`-47.8%`**) | **`974–989 ms`** |
| **14B TP-4** | `4` | `1.301` (`-17.7%`) | `393.4 s` | `268.4 s` / `343.2 s` | `509.0 ms` | `625.4 ms` (`-69.2%`) | `561–575 ms` |
| **32B TP-4** | `16` | `0.844` *(base)* | `606.3 s` | `387.6 s` / `487.2 s` | `1,549.5 ms` | `3,723.6 ms` *(base)* | `3,571–3,650 ms` |
| **32B TP-4** | **`8`** | **`0.820`** (`-2.8%`) | `624.4 s` | `411.0 s` / `521.4 s` | `1,273.7 ms` | **`1,906.4 ms`** (**`-48.8%`**) | **`1,801–1,820 ms`** |
| **32B TP-4** | `4` | `0.686` (`-18.7%`) | `746.0 s` | `511.5 s` / `651.6 s` | `954.7 ms` | `1,133.9 ms` (`-69.5%`) | `1,058–1,079 ms` |

**Workload 2 (`W2_mixed` — 2 long @ `t=0` + 2 short @ `t=+500 ms`, 64 gen tok each):**

| Model | Chunk | Agg tok/s *(vs `16`)* | Wall Time | `short_p0` TTFT | `short_p0` TPOT *During Prefill* *(vs `16`)* | `short_p0` / `short_p1` Complete | `long_0` TTFT / Complete |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **7B TP-4** | `16` | `3.079` *(base)* | `83.1 s` | `2.8 s` | `831.3 ms` *(base)* | `55.2 s` / `58.7 s` | `70.9 s` / `83.1 s` |
| **7B TP-4** | **`8`** | **`3.015`** (`-2.1%`) | `84.9 s` | `3.6 s` | **`405.9 ms`** (**`-51.2%`**) | **`29.2 s` / `31.8 s`** (**`-47%`**) | `73.4 s` / `84.9 s` |
| **7B TP-4** | `4` | `2.592` (`-15.8%`) | `98.8 s` | `4.4 s` | `234.1 ms` (`-71.8%`) | `19.2 s` / `22.6 s` (`-63%`) | `87.5 s` / `98.8 s` |
| **14B TP-4** | `16` | `1.479` *(base)* | `173.1 s` | `6.3 s` | `1,731.1 ms` *(base)* | `115.4 s` / `122.8 s` | `148.1 s` / `173.1 s` |
| **14B TP-4** | **`8`** | **`1.432`** (`-3.2%`) | `178.7 s` | `6.5 s` | **`844.2 ms`** (**`-51.2%`**) | **`59.7 s` / `66.1 s`** (**`-47%`**) | `155.4 s` / `178.7 s` |
| **14B TP-4** | `4` | `1.234` (`-16.6%`) | `207.4 s` | `9.5 s` | `487.4 ms` (`-71.8%`) | `40.2 s` / `46.9 s` (`-63%`) | `184.1 s` / `207.4 s` |
| **32B TP-4** | `16` | `0.783` *(base)* | `326.9 s` | `11.5 s` | `3,317.0 ms` *(base)* | `220.5 s` / `234.3 s` | `280.1 s` / `326.9 s` |
| **32B TP-4** | **`8`** | **`0.762`** (`-2.7%`) | `336.0 s` | `13.4 s` | **`1,618.1 ms`** (**`-51.2%`**) | **`115.3 s` / `127.6 s`** (**`-47%`**) | `291.7 s` / `336.0 s` |
| **32B TP-4** | `4` | `0.645` (`-17.6%`) | `397.2 s` | `17.6 s` | `966.3 ms` (`-70.9%`) | `78.4 s` / `92.2 s` (`-63%`) | `353.3 s` / `397.2 s` |

- **Token-ID parity:** **72 / 72 request streams (`6,912` generated tokens) are 100% bit-for-bit `EXACT`** across `chunk=16, 8, 4` within each model. Against independent single-node references on `short_p0`: **7B `32/32`**, **14B `32/32`**, **32B `30/32`** *(same step-15 cross-ISA knife-edge tie documented in the Phase 2 parity diagnostic; full x86-reference parity is not claimed on 32B)*.
- **Cluster stability:** Zero throttling (`throttled=0x0`), temps `58.2–63.7°C`, clean 4-rank shutdown (`procs=CLEAN`) across all 9 runs (`7B` `1,175–1,202 MiB` RSS, `14B` `2,400–2,509 MiB` RSS, `32B` `5,292–5,319 MiB` RSS).
- **Why `chunk=8` wins across all three models:** `int4_matmul_reuse` already tiles batches internally at `batch ≤ 8` to stay inside Cortex-A76 64 KB L1D. Consequently, `chunk=16` offers almost no matmul advantage over `chunk=8` (`+2.1% to +3.2%` mixed throughput) while doubling decode-during-prefill stalls; dropping to `chunk=4` halves weight reuse per stream and incurs a steep `-15.8% to -18.7%` throughput penalty.
- **Recommended default:** **`prefill_chunk=8, max_batch_tokens=8`** for **all three TP-4 models (7B, 14B, 32B)** (with `4 / 4` available as an interactive-priority option when halving decode stalls further outweighs `-16% to -19%` throughput).

### Experiment 2 — 32B Bounded Decode-Priority Scheduling (`chunk=8` SRPF vs `2:1`)

Tested in isolated [tp_daemon_decodeprio_20261214.cpp](../distributed/tp/tp_daemon_decodeprio_20261214.cpp) on 32B TP-4 (`chunk=8, max_batch_tokens=8`, `slots=4`, `conc=4`, `max_pos=1024`, identical `W1_4long` & `W2_mixed` workloads). Raw logs: [cpu32b_decodeprio_exp2_20261214.txt](../results/cpu32b_decodeprio_exp2_20261214.txt) · [cpu32b_decodeprio_exp2_20261214.jsonl](../results/cpu32b_decodeprio_exp2_20261214.jsonl).

| Workload & Policy (`chunk=8`) | Wall Time | Agg tok/s | Max TTFT | `short_p0` TPOT *During Prefill* | Max p95 TPOT | `short_p0` Complete | Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W1_4long` — `SRPF_c8`** *(baseline)* | `623.9 s` | **`0.821`** | **`519.5 s`** | — (`1,747–1,774 ms` peers) | `1,849.0 ms` | — | `EXACT` |
| **`W1_4long` — `2:1` decode-prio** | `643.5 s` (`+3.1%`) | `0.796` (`-3.0%`) | `548.7 s` (`+29.2 s`) | — (`1,114–1,659 ms` peers) | `1,860.7 ms` *(flat)* | — | `EXACT` |
| **`W2_mixed` — `SRPF_c8`** *(baseline)* | `329.0 s` | **`0.778`** | **`283.6 s`** | `1,576.6 ms` | `1,662.5 ms` | `112.7 s` | `EXACT` |
| **`W2_mixed` — `2:1` decode-prio** | `354.3 s` (`+7.7%`) | `0.723` (`-7.1%`) | `310.3 s` (`+26.7 s`) | `1,404.5 ms` (`-10.9%`) | `1,649.3 ms` *(flat)* | `101.4 s` (`-10.0%`) | `EXACT` |

- **Conclusion:** **Retain `prefill_chunk=8, max_batch_tokens=8` with plain SRPF. Do not promote `2:1` or implement `3:1`.** Because 1 in 3 steps is still a full `chunk=8` prefill+decode step, p95 TPOT stays pinned at `1.65–1.86 s` while mixed aggregate throughput drops `-7.1%` and long-prompt TTFT increases `+9.4%` (`+26.7 s`). Cluster health was clean throughout (`58.7–63.7°C`, `throttled=0x0`, `procs=CLEAN`).

### Experimental: 32B TP-4 KV Prefix Caching

Tested in isolated, opt-in [tp_daemon_prefixcache_20261214.cpp](../distributed/tp/tp_daemon_prefixcache_20261214.cpp) + [tp_prefixcache_http_server_20261214.py](../server/tp_prefixcache_http_server_20261214.py) (production `tp_daemon_20261213.cpp`, `tp14b_http_server_20261213.py`, FP16 KV, and SRPF defaults untouched). Raw artefacts: [cpu32b_prefix_cache_20261214.txt](../results/cpu32b_prefix_cache_20261214.txt) · [cpu32b_prefix_cache_20261214.jsonl](../results/cpu32b_prefix_cache_20261214.jsonl) · [cpu32b_prefix_cache_20261214.py](../results/cpu32b_prefix_cache_20261214.py) · [cpu32b_prefix_cache_20261214.md](../results/cpu32b_prefix_cache_20261214.md).

- **Configuration:** `Qwen2.5-Coder-32B-Instruct` LittleBit INT4 across 4× Raspberry Pi 5 (8 GB), TP-4, **FP32 KV**, `max_slots=4`, `prefill_chunk=8`, `max_batch_tokens=8`, `max_pos=1024`, SRPF scheduling, greedy decoding, OpenAI-compatible SSE HTTP interface.
- **Prompts:** `552`-token shared coding repository prefix; `P_base=621`, `P_partial_1=625`, `P_partial_2=623`, `P_partial_3=648`, `P_partial_4=599`, and unrelated `P_other=729` tokens (`32` generated tokens in `S0–S5`; `8` generated tokens in `S6`).

| Scenario | Request | Hit Type | Reused / Prompt | TTFT | Prefill | Decode TPOT | Complete | Cache (`MiB` / entries / evict) | Parity vs Uncached |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S0 Uncached** (`0 MiB`) | `S0_unc_base` | `miss` *(cold baseline)* | `0 / 621` | `135.29 s` | `135.28 s` | `709.3 ms` | `157.28 s` | `0.0 / 0 / 0` | reference |
| **S0 Uncached** (`0 MiB`) | `S0_unc_part1` | `miss` *(cold baseline)* | `0 / 625` | `133.92 s` | `133.90 s` | `696.6 ms` | `155.51 s` | `0.0 / 0 / 0` | reference |
| **S1 Cold miss** (`256 MiB`) | `S1_cold_base` | `miss` *(cold)* | `0 / 621` | `133.31 s` | `133.29 s` | `710.2 ms` | `155.32 s` | `77.6 / 1 / 0` | **`EXACT 32/32`** |
| **S2 Warm exact** (`256 MiB`) | `S2_warm_exact` | `exact` *(hit)* | `620 / 621` | **`0.74 s`** (**`182.8×`**) | `0.71 s` | `700.6 ms` | **`22.46 s`** (**`7.0×`**) | `77.6 / 1 / 0` | **`EXACT 32/32`** |
| **S3 Warm partial** (`256 MiB`) | `S3_warm_partial` | `partial` *(hit)* | `554 / 625` | **`17.33 s`** (**`7.7×`**) | `17.30 s` | `706.3 ms` | **`39.22 s`** (**`4.0×`**) | `155.8 / 2 / 0` | **`EXACT 32/32`** |
| **S4 Conc=4 shared** (`256 MiB`) | `S4_c4_base` | `exact` *(concurrent)* | `620 / 621` | `1.96 s` | `1.84 s` | `1,826.6 ms` | `58.58 s` | `236.8 / 3 / 1` | **`EXACT 32/32`** |
| **S4 Conc=4 shared** (`256 MiB`) | `S4_c4_part1` | `exact` *(concurrent)* | `624 / 625` | `1.96 s` | `1.84 s` | `1,826.6 ms` | `58.58 s` | `236.8 / 3 / 1` | **`EXACT 32/32`** |
| **S4 Conc=4 shared** (`256 MiB`) | `S4_c4_part2` | `partial` *(concurrent)* | `554 / 623` | `25.75 s` | `25.64 s` | `1,390.5 ms` | `68.85 s` | `236.8 / 3 / 1` | — |
| **S4 Conc=4 shared** (`256 MiB`) | `S4_c4_part3` | `partial` *(concurrent)* | `554 / 648` | `56.35 s` | `48.88 s` | `766.7 ms` | `80.11 s` | `236.8 / 3 / 1` | — |
| **S5 Cancel + verify** (`256 MiB`) | `S5_post_cancel` | `partial` *(post-cancel)* | `554 / 621` | `16.26 s` | `16.23 s` | `703.8 ms` | `38.07 s` | `233.5 / 3 / 3` | **`EXACT 32/32`** |
| **S6 LRU eviction** (`96 MiB`) | `S6_fill_1` | `miss` *(cold)* | `0 / 621` | `133.49 s` | `133.48 s` | `703.7 ms` | `138.42 s` | `77.6 / 1 / 0` | — |
| **S6 LRU eviction** (`96 MiB`) | `S6_evict_2` | `miss` *(cold)* | `0 / 729` | `159.32 s` | `159.31 s` | `710.0 ms` | `164.29 s` | `91.1 / 1 / 1` | — |

- **Hit-class breakdown (vs uncached `S0` baseline):**
  - **Cold miss (`S1`):** `133.31 s` TTFT / `155.32 s` complete vs `135.29 s` / `157.28 s` uncached — negligible cache-insert overhead, `EXACT 32/32` parity.
  - **Exact prefix hit (`S2`, `620/621` reused):** **`182.8×` faster TTFT** (`135.29 s → 0.74 s`) and **`7.0×` faster completion** (`157.28 s → 22.46 s`), `EXACT 32/32` parity.
  - **Partial prefix hit (`S3`, `554/625` reused):** **`7.7×` faster TTFT** (`133.92 s → 17.33 s`) and **`4.0×` faster completion** (`155.51 s → 39.22 s`), `EXACT 32/32` parity.
  - **Four concurrent shared-prefix requests (`S4`):** `128` generated tokens across 4 simultaneous ~625-token prompts in **`80.12 s` wall time (`1.598 agg tok/s`)**, with copy-on-restore into private per-slot KV buffers preserving **`EXACT 32/32` parity** on both `P_base` and `P_partial_1`.
- **Cancellation & LRU eviction safety:**
  - **`S5` cancellation:** Mid-decode client disconnect on `P_partial_4` (sharing the 554-token cached prefix) cleanly freed the slot (`active=0`, `cancelled=1`, `ref_count` decremented); subsequent `S5_post_cancel` reused `554/621` tokens with `EXACT 32/32` parity.
  - **`S6` bounded LRU eviction:** Under a `96 MiB/Pi` cap, inserting `P_other` (`729` tok = `91.1 MiB`) evicted `P_base` (`77.6 MiB`), keeping resident cache at `91.1 MiB <= 96.0 MiB` (`evictions=1`, `entries=1`).
- **Memory & cluster health:** Peak RSS rose from `5,303 MiB` (`S0`) to **`5,542 MiB`** (`S4` with `236.8 MiB` cached FP32 KV at `128 KiB/token/Pi`, matching the `+239 MiB` delta; `5,429–6,652 MiB` available RAM across all 4 Pis). Temps stayed `58.7–64.2°C`, **`throttled=0x0`**, and `procs=CLEAN` on all 4 Pis after every teardown.
- **Scope qualification:** These speedups are **benchmark-specific to workloads with repeated or overlapping prompt prefixes** (e.g., shared repository context or multi-turn sessions) and **not a general inference speedup claim**; uncached cold prompts and per-token decode speed (`~700 ms/tok` single-request) are unchanged. The feature remains **opt-in and experimental**.

### Experimental: Three-Model TP-4 KV Prefix Cache Benchmark (`7B` / `14B` / `32B`, 3 Paired Reps)

Controlled `cache=off` (`0 MiB`) vs `cache=on` (`256 MiB` for `W1–W4`; tight `32 / 80 / 96 MiB` caps for `W5` pressure) across all three TP-4 models under identical prompt token IDs, `max_pos=1024`, `slots=4`, `chunk=8`, FP32 KV, SRPF, greedy decoding, and `eth1=2500M` pre-flight checks. Full report & artefacts: [cpu_tp4_prefix_cache_3model_bench_20261214.md](../results/cpu_tp4_prefix_cache_3model_bench_20261214.md) · [cpu_tp4_prefix_cache_3model_bench_20261214.py](../results/cpu_tp4_prefix_cache_3model_bench_20261214.py) · [cpu_tp4_prefix_cache_3model_bench_20261214.txt](../results/cpu_tp4_prefix_cache_3model_bench_20261214.txt) · [cpu_tp4_prefix_cache_3model_bench_20261214.jsonl](../results/cpu_tp4_prefix_cache_3model_bench_20261214.jsonl).

| Model (`KV/tok/Pi`) | W1 Cold TTFT (`621` tok) Off → On | W2 Exact Hit TTFT (`620/621`) Off → On | W2 Complete Off → On | W3 4-Turn Session Wall Off → On | W4 Conc=4 Shared Wall Off → On | W4 Agg tok/s Off → On | Restore Overhead | Peak Cache / RSS HWM | Parity (`W1–W4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **7B TP-4** (`28 KiB`) | `35.45 → 34.65 s` | `34.55 → 0.18 s` (**`194.1×`**) | `40.16 → 5.86 s` (**`6.86×`**) | `191.24 → 43.73 s` (**`-147.51 s` / `4.37×`**) | `151.56 → 26.40 s` (**`-125.16 s` / `5.74×`**) | `0.845 → 4.848` | `3.34 ms` | `148.8 MiB` / `1,345 MiB` | **`30/30 EXACT`** |
| **14B TP-4** (`96 KiB`) | `74.01 → 73.62 s` | `73.70 → 0.40 s` (**`183.3×`**) | `85.32 → 12.06 s` (**`7.07×`**) | `406.65 → 92.85 s` (**`-313.79 s` / `4.38×`**) | `321.63 → 62.65 s` (**`-258.98 s` / `5.13×`**) | `0.398 → 2.043` | `11.41 ms` | `252.1 MiB` / `2,756 MiB` | **`30/30 EXACT`** |
| **32B TP-4** (`128 KiB`) | `133.77 → 134.70 s` | `134.31 → 0.77 s` (**`174.9×`**) | `156.43 → 23.01 s` (**`6.80×`**) | `734.93 → 167.54 s` (**`-567.40 s` / `4.39×`**) | `581.72 → 112.68 s` (**`-469.04 s` / `5.16×`**) | `0.220 → 1.136` | `15.17 ms` | `238.5 MiB` / `5,546 MiB` | **`30/30 EXACT`** |

- **Verification & recommendation:** **`90/90` paired streams (`2,880` tokens) matched `EXACT 32/32`** (`first_diff = -1`), `W5` verified bounded LRU eviction (`ev=4`), active-entry protection (`prot=1`), cancellation, and clean restart across all three models (`58.7–66.4°C`, `throttled=0x0`, `procs=CLEAN`). **Recommendation:** promote KV prefix caching as an **opt-in feature for all three TP-4 models** (`--prefix-cache-mib 256` on 7B/32B, `256–512` on 14B) while keeping production defaults (`0` / cache disabled) untouched until FP16 KV integration is completed.

### 7B / 14B / 32B Measured TP-4 Scaling Summary (4× Raspberry Pi 5, 2.5 GbE)

| Model (LittleBit INT4 TP-4) | Active Weights / Pi | Single-Request Decode *(per-req)* | 4-Request Aggregate *(incl. prefill, 128 gen tok)* | Peak RSS / Pi (`4K` FP16 KV, 1 slot) |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen2.5-Coder-7B`** | `1.08 GiB` | **`5.95–6.33 tok/s`** | **`8.898 tok/s`** *(direct TP)* | `1,126 MiB` |
| **`Qwen2.5-Coder-14B`** | `2.07 GiB` | **`3.17–3.28 tok/s`** | **`4.472 tok/s`** *(direct TP)* · **`4.460 tok/s`** *(HTTP)* | `2,294 MiB` |
| **`Qwen2.5-Coder-32B`** | `4.66 GiB` | **`1.31–1.52 tok/s`** | **`2.272 tok/s`** *(HTTP)* | `5,036 MiB` (`5,303 MiB` at `1K×4` FP32 KV) |

## 7. Cross-Platform ARM64 Portability Check — Apple M2 Pro (CPU-Only NEON)

Running the identical `tp_engine_longctx_20261213.cpp` (`--world 1`, 6 P-cores, zero Metal GPU) on an Apple M2 Pro Mac mini ([cpu7b_m2pro_bench_20261213.txt](../results/cpu7b_m2pro_bench_20261213.txt)):
- **7B INT4 `p0` (34 tok, FP16 KV):** **`15.523 tok/s`** decode (`56.9 ms` med TPOT), `34.76 tok/s` prefill, **`EXACT 32/32`** parity (`73.8 GB/s` effective INT4 bandwidth).
- **7B INT4 `4K` (3,840 tok):** **`13.219 tok/s`** decode, `33.13 tok/s` prefill, exact `"ORION-4829-DELTA"` needle recall (32/32 identical tokens to 4-Pi TP-4).
- **7B INT4 `8K` (7,680 tok):** **`12.067 tok/s`** decode, `28.77 tok/s` prefill, exact needle + verbatim function definition recall (32/32 identical tokens to 4-Pi TP-4).

## 8. Reproducing the Baseline

```bash
# 14B TP-4 core benchmark (1, 2, 4 concurrent)
python3 -u results/cpu14b_tp4_bench_20261213.py

# 7B TP-4 regression benchmark
python3 -u results/cpu7b_tp4_regression_20261213.py

# 14B TP-4 HTTP acceptance + full 4-rank restart test
python3 -u results/cpu14b_tp4_http_acceptance_20261213.py
python3 -u results/cpu14b_tp4_http_restart_test_20261213.py

# 4K & 8K long-context benchmark (7B & 14B)
python3 -u results/cpu_tp4_longctx_bench_20261213.py
```

## 9. Experimental: TP-4 Inference Speed Optimisation Campaign (2026-12-28)

Full ranked report, per-experiment tables, 5-repeat production validation, and clean production integration patch:
- Report: [TP4_SPEED_OPTIMISATION_REPORT_20261228.md](TP4_SPEED_OPTIMISATION_REPORT_20261228.md)
- Integration guide & rollback: [TP4_PROD_INTEGRATION_GUIDE_20261228.md](TP4_PROD_INTEGRATION_GUIDE_20261228.md)
- Clean patch (against `distributed_cpu`): [tp4_prod_integration_20261228.patch](../patches/tp4_prod_integration_20261228.patch)

**Combined 5-configuration ablation (`prefill_chunk=8, max_batch_tokens=8`, `throttled=0x0`, 100% `EXACT` parity across all rows; [exp_combined_3opt_20261228.json](../results/exp_combined_3opt_20261228.json)):**

| Model | Configuration | 1-Req Decode (`p0`) | TTFT (`p0`) | 4-Req Agg | 8K-Ctx Decode (`attn`) | Peak RSS / Pi | Parity (`1r / 4r`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **7B** | Original baseline | `5.526 tok/s` | `2,214 ms` | `7.437 tok/s` | `4.280 tok/s` (`40.0 ms`) | `1,175 MiB` | Baseline |
| **7B** | Hybrid INT4 only | `4.826 tok/s` | `2,025 ms` | `7.088 tok/s` | `4.418 tok/s` (`36.8 ms`) | `1,175 MiB` | `EXACT / EXACT` |
| **7B** | Hybrid INT4 + `draft05b` (`K=4`) | **`7.052 tok/s`** (`+27.6%`) | `1,777 ms` | `7.962 tok/s` | `4.381 tok/s` (`36.3 ms`) | `1,175 MiB`\* | `EXACT / EXACT` |
| **7B** | Hybrid INT4 + Q8 GQA | `5.409 tok/s` | `1,651 ms` | **`8.393 tok/s`** (`+12.9%`) | `4.553 tok/s` (`36.4 ms`) | **`1,119 MiB`** | `EXACT / EXACT` |
| **7B** | **All Three Combined** | **`6.934 tok/s`** (**`+25.5%`**) | **`1,566 ms`** (**`-29.3%`**) | **`8.133 tok/s`** (**`+9.4%`**) | **`4.659 tok/s`** (**`+8.9%`**) | **`1,119 MiB`**\* | **`EXACT / EXACT`** |
| **14B** | Original baseline | `2.829 tok/s` | `4,160 ms` | `3.709 tok/s` | `1.886 tok/s` (`119.0 ms`) | `2,481 MiB` | Baseline |
| **14B** | Hybrid INT4 only | `2.485 tok/s` | `3,699 ms` | `3.470 tok/s` | `1.921 tok/s` (`113.5 ms`) | `2,481 MiB` | `EXACT / EXACT` |
| **14B** | Hybrid INT4 + `draft05b` (`K=3`) | **`4.530 tok/s`** (`+60.1%`) | **`3,370 ms`** | **`4.193 tok/s`** (`+13.0%`) | `1.935 tok/s` (`112.6 ms`) | `2,481 MiB`\* | `EXACT / EXACT` |
| **14B** | Hybrid INT4 + Q8 GQA | `2.804 tok/s` | `3,488 ms` | `3.948 tok/s` | **`2.340 tok/s`** (**`+24.1%`**, `68.1 ms`) | **`2,294 MiB`** | `EXACT / EXACT` |
| **14B** | **All Three Combined** | **`4.580 tok/s`** (**`+61.9%`**) | **`3,438 ms`** (**`-17.4%`**) | `3.708 tok/s` | **`2.298 tok/s`** (**`+21.8%`**, `68.0 ms`) | **`2,294 MiB`**\* | **`EXACT / EXACT`** |

*\*`draft05b` adds `+325–331 MiB` RSS on rank 0 (`rpi5d`) only (`0 MiB` on ranks 1–3). Based on 5-repeat `p0` + `long` validation, the recommended production speculative depths are **`7B: K=2`** and **`14B: K=3`**, gated to `active_slots == 1`. Chunked TP-4 all-reduce overlap (`-7.6% to -32.9%`) and N-gram drafting were rejected.*
