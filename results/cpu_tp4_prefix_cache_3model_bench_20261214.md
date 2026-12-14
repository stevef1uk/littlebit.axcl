# Three-Model TP-4 KV Prefix Cache Benchmark (`2026-12-14`)

## 1. Executive Summary & Three-Model Comparison

This benchmark measures the real-world latency, throughput, memory, correctness, and stability impact of exact- and partial-prefix KV caching across **Qwen2.5-Coder-7B-Instruct**, **Qwen2.5-Coder-14B-Instruct**, and **Qwen2.5-Coder-32B-Instruct** on the 4× Raspberry Pi 5 (8 GB) 2.5 GbE TP-4 cluster.

- **Compared configurations (identical per model):**
  - **A (Cache OFF):** `tp-daemon-prefixcache` with `LITTLEBIT_PREFIX_CACHE_MIB=0`.
  - **B (Cache ON):** `tp-daemon-prefixcache` with `LITTLEBIT_PREFIX_CACHE_MIB=256` (`W1–W4`) and model-proportional tight caps (`32 / 80 / 96 MiB`) for `W5` cache pressure.
- **Constant parameters across all three models:** 4× Pi 5 TP-4 (`eth1=2500M` verified), LittleBit INT4 weights, **FP32 KV**, `max_pos=1024`, `max_slots=4`, `prefill_chunk=8`, `max_batch_tokens=8`, SRPF continuous batching, greedy decoding, `max_tokens=32` (`W1–W4`; `8/48` in `W5`), OpenAI-compatible SSE HTTP interface (`server/tp_prefixcache_http_server_20261214.py`). **Production daemons, HTTP servers, FP16 KV settings, and scheduling defaults were not modified.**
- **Repetitions:** 3 paired repetitions (`A` vs `B`) per model, run sequentially (`7B → 14B → 32B`) after a clean 7B & 14B compatibility pilot. All values below report **median (min–max)** over the 3 paired repetitions.

### Headline Summary Across All Three Models (Medians over 3 Paired Reps)

| Model (FP32 KV / tok / Pi) | W1 Cold TTFT (`621` tok) Off → On | W2 Exact Hit TTFT (`620/621`) Off → On (Saved) | W2 Exact Complete Off → On (Saved) | W3 4-Turn Session Wall Off → On (Saved) | W4 Conc=4 Shared Wall Off → On (Saved) | W4 Agg tok/s Off → On | Peak Cache / Peak RSS HWM | Parity (`W1–W4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **7B TP-4** (`28 KiB/tok`) | `35.45 s → 34.65 s` | `34.55 s → 0.18 s` (**`-34.37 s` / `-99.5%` / `194.1×`**) | `40.16 s → 5.86 s` (**`-34.31 s` / `-85.4%` / `6.86×`**) | `191.24 s → 43.73 s` (**`-147.51 s` / `-77.1%` / `4.37×`**) | `151.56 s → 26.40 s` (**`-125.16 s` / `-82.6%` / `5.74×`**) | `0.845 → 4.848` (`5.74×`) | `148.8 MiB` / `1,345 MiB` (`+149 MiB`) | **`30/30 EXACT`** |
| **14B TP-4** (`96 KiB/tok`) | `74.01 s → 73.62 s` | `73.70 s → 0.40 s` (**`-73.30 s` / `-99.5%` / `183.3×`**) | `85.32 s → 12.06 s` (**`-73.26 s` / `-85.9%` / `7.07×`**) | `406.65 s → 92.85 s` (**`-313.79 s` / `-77.2%` / `4.38×`**) | `321.63 s → 62.65 s` (**`-258.98 s` / `-80.5%` / `5.13×`**) | `0.398 → 2.043` (`5.13×`) | `252.1 MiB` / `2,756 MiB` (`+254 MiB`) | **`30/30 EXACT`** |
| **32B TP-4** (`128 KiB/tok`) | `133.77 s → 134.70 s` | `134.31 s → 0.77 s` (**`-133.55 s` / `-99.4%` / `174.9×`**) | `156.43 s → 23.01 s` (**`-133.42 s` / `-85.3%` / `6.80×`**) | `734.93 s → 167.54 s` (**`-567.40 s` / `-77.2%` / `4.39×`**) | `581.72 s → 112.68 s` (**`-469.04 s` / `-80.6%` / `5.16×`**) | `0.220 → 1.136` (`5.16×`) | `238.5 MiB` / `5,546 MiB` (`+232 MiB`) | **`30/30 EXACT`** |

*Scope note: All speedups are benchmark-specific to workloads with repeated or overlapping prompt prefixes. Uncached cold prompts (`W1`) and per-token decode speed (`~179 ms` 7B, `~373 ms` 14B, `~710 ms` 32B) are unchanged.*

---

## 2. Per-Model Detailed Results (Cache OFF vs Cache ON)

Prompts (identical token IDs across all three models): `552`-token shared repository context; `P_base=621`, `P_partial_1=625`, `P_partial_2=623`, `P_partial_3=648`, `P_other=729`; `W3` 4-turn coding session `W3_t1=594 → W3_t2=693 → W3_t3=781 → W3_t4=857` tokens.

### 2.1 Qwen2.5-Coder-7B-Instruct (`28,672 B/tok/Pi`, `256 MiB` cache / `32 MiB` W5 pressure)

- **Fingerprint:** `qwen2_5_coder_7b|dir=.../cpu_qwen7b_tp4_20261213/rank_0|w=4|mp=1024|H=3584|L=28|qh=28|kvh=4|hd=128|I=18944|V=152064|rope=1e+06|eps=1e-06|kv=f32`
- **W1–W4 Cache Stats (Cache ON):** `9` hits / `1` miss (`90.0%` hit ratio), `5,523 / 6,684` prompt tokens reused (`82.6%`), peak cache `148.8 MiB`, lookup `0.00–0.01 ms`, restore `2.94–4.22 ms`.

| Workload | Metric | Cache OFF — Median (Range) | Cache ON — Median (Range) | Saved (Absolute / %) | Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **W1 Cold** (`0/621` cached) | TTFT / Prefill | `35.45 s` (`34.80–36.17 s`) | `34.65 s` (`34.60–34.71 s`) | `+0.80 s` (`-2.3%` noise) | `1.02×` |
| **W1 Cold** (`32` gen tok) | Decode / TPOT (med/p95) | `5.67 s` (`181.3 / 213.3 ms`) | `5.70 s` (`178.1 / 211.9 ms`) | `-0.03 s` (unchanged) | `1.00×` |
| **W1 Cold** | Total Complete | `41.12 s` (`40.47–41.94 s`) | `40.35 s` (`40.34–40.36 s`) | `+0.77 s` (`-1.9%`) | `1.02×` |
| **W2 Exact** (`620/621` cached) | TTFT / Prefill | `34.55 s` (`34.53–34.59 s`) | **`0.18 s`** (`0.17–0.18 s`) | **`-34.37 s` (`-99.5%`)** | **`194.1×`** |
| **W2 Exact** (`32` gen tok) | Decode / TPOT (med/p95) | `5.62 s` (`178.2 / 207.8 ms`) | `5.68 s` (`179.9 / 204.1 ms`) | `-0.06 s` (unchanged) | `0.99×` |
| **W2 Exact** | Total Complete (`lk/rs`) | `40.16 s` (`40.13–40.31 s`) | **`5.86 s`** (`5.74–5.90 s`, `0.01/3.34 ms`) | **`-34.31 s` (`-85.4%`)** | **`6.86×`** |
| **W3 4-Turn** (`2,621/2,925 = 89.6%`) | Sum TTFT / Sum Decode | `168.19 s` / `23.07 s` | **`20.43 s`** / `23.29 s` | **`-147.76 s` TTFT (`-87.9%`)** | **`8.23×`** TTFT |
| **W3 4-Turn** (`128` gen tok) | Total Wall / Agg tok/s | `191.24 s` (`190.46–191.74 s`) · `0.669` | **`43.73 s`** (`43.68–43.87 s`) · **`2.927`** | **`-147.51 s` (`-77.1%`)** | **`4.37×`** |
| **W4 Conc=4** (`2,282/2,517 = 90.7%`) | Mean TTFT / Wall | `117.78 s` / `151.56 s` (`151.07–151.96 s`) | **`10.02 s`** / **`26.40 s`** (`25.32–26.86 s`) | **`-125.16 s` (`-82.6%`)** | **`5.74×`** |
| **W4 Conc=4** (`128` gen tok) | Aggregate tok/s | `0.845` (`0.842–0.847`) | **`4.848`** (`4.766–5.054`) | **`+4.003 tok/s` (`+473.7%`)** | **`5.74×`** |

### 2.2 Qwen2.5-Coder-14B-Instruct (`98,304 B/tok/Pi`, `256 MiB` cache / `80 MiB` W5 pressure)

- **Fingerprint:** `qwen2_5_coder_14b|dir=.../cpu_qwen14b_tp4_r0_20261213|w=4|mp=1024|H=5120|L=48|qh=40|kvh=8|hd=128|I=13824|V=152064|rope=1e+06|eps=1e-06|kv=f32`
- **W1–W4 Cache Stats (Cache ON):** `9` hits / `1` miss (`90.0%` hit ratio), `5,453 / 6,684` prompt tokens reused (`81.6%`), peak cache `252.1 MiB`, lookup `0.00–0.01 ms`, restore `10.13–14.33 ms`.

| Workload | Metric | Cache OFF — Median (Range) | Cache ON — Median (Range) | Saved (Absolute / %) | Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **W1 Cold** (`0/621` cached) | TTFT / Prefill | `74.01 s` (`73.69–75.58 s`) | `73.62 s` (`73.51–74.29 s`) | `+0.39 s` (`-0.5%` noise) | `1.01×` |
| **W1 Cold** (`32` gen tok) | Decode / TPOT (med/p95) | `11.63 s` (`372.0 / 404.0 ms`) | `11.70 s` (`372.8 / 408.7 ms`) | `-0.07 s` (unchanged) | `0.99×` |
| **W1 Cold** | Total Complete | `85.69 s` (`85.32–87.08 s`) | `85.21 s` (`85.16–86.01 s`) | `+0.48 s` (`-0.6%`) | `1.01×` |
| **W2 Exact** (`620/621` cached) | TTFT / Prefill | `73.70 s` (`73.43–75.10 s`) | **`0.40 s`** (`0.39–0.44 s`) | **`-73.30 s` (`-99.5%`)** | **`183.3×`** |
| **W2 Exact** (`32` gen tok) | Decode / TPOT (med/p95) | `11.73 s` (`373.3 / 418.2 ms`) | `11.68 s` (`376.1 / 400.8 ms`) | `+0.05 s` (unchanged) | `1.00×` |
| **W2 Exact** | Total Complete (`lk/rs`) | `85.32 s` (`85.20–86.84 s`) | **`12.06 s`** (`11.95–12.31 s`, `0.01/11.41 ms`) | **`-73.26 s` (`-85.9%`)** | **`7.07×`** |
| **W3 4-Turn** (`2,621/2,925 = 89.6%`) | Sum TTFT / Sum Decode | `359.08 s` / `47.57 s` | **`44.75 s`** / `48.17 s` | **`-314.33 s` TTFT (`-87.5%`)** | **`8.02×`** TTFT |
| **W3 4-Turn** (`128` gen tok) | Total Wall / Agg tok/s | `406.65 s` (`406.51–407.84 s`) · `0.315` | **`92.85 s`** (`92.75–92.98 s`) · **`1.379`** | **`-313.79 s` (`-77.2%`)** | **`4.38×`** |
| **W4 Conc=4** (`2,212/2,517 = 87.9%`) | Mean TTFT / Wall | `250.15 s` / `321.63 s` (`321.01–322.67 s`) | **`34.20 s`** / **`62.65 s`** (`62.45–62.96 s`) | **`-258.98 s` (`-80.5%`)** | **`5.13×`** |
| **W4 Conc=4** (`128` gen tok) | Aggregate tok/s | `0.398` (`0.397–0.399`) | **`2.043`** (`2.033–2.050`) | **`+1.645 tok/s` (`+413.3%`)** | **`5.13×`** |

### 2.3 Qwen2.5-Coder-32B-Instruct (`131,072 B/tok/Pi`, `256 MiB` cache / `96 MiB` W5 pressure)

- **Fingerprint:** `qwen2_5_coder_32b|dir=.../cpu_qwen32b_tp4_r0_20261213|w=4|mp=1024|H=5120|L=64|qh=40|kvh=8|hd=128|I=27648|V=152064|rope=1e+06|eps=1e-06|kv=f32`
- **W1–W4 Cache Stats (Cache ON):** `9` hits / `1` miss (`90.0%` hit ratio), `5,453 / 6,684` prompt tokens reused (`81.6%`), peak cache `238.5 MiB`, lookup `0.00–0.01 ms`, restore `13.62–19.01 ms`.

| Workload | Metric | Cache OFF — Median (Range) | Cache ON — Median (Range) | Saved (Absolute / %) | Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **W1 Cold** (`0/621` cached) | TTFT / Prefill | `133.77 s` (`133.68–153.21 s`) | `134.70 s` (`133.70–135.67 s`) | `-0.93 s` (`+0.7%` noise) | `0.99×` |
| **W1 Cold** (`32` gen tok) | Decode / TPOT (med/p95) | `22.16 s` (`717.1 / 750.5 ms`) | `22.23 s` (`709.9 / 763.9 ms`) | `-0.07 s` (unchanged) | `1.00×` |
| **W1 Cold** | Total Complete | `155.94 s` (`155.72–177.94 s`) | `156.84 s` (`155.93–157.93 s`) | `-0.90 s` (`+0.6%`) | `0.99×` |
| **W2 Exact** (`620/621` cached) | TTFT / Prefill | `134.31 s` (`133.84–136.97 s`) | **`0.77 s`** (`0.77–0.78 s`) | **`-133.55 s` (`-99.4%`)** | **`174.9×`** |
| **W2 Exact** (`32` gen tok) | Decode / TPOT (med/p95) | `22.12 s` (`707.0 / 744.6 ms`) | `22.24 s` (`710.6 / 759.5 ms`) | `-0.12 s` (unchanged) | `0.99×` |
| **W2 Exact** | Total Complete (`lk/rs`) | `156.43 s` (`155.87–160.10 s`) | **`23.01 s`** (`22.82–23.24 s`, `0.01/15.17 ms`) | **`-133.42 s` (`-85.3%`)** | **`6.80×`** |
| **W3 4-Turn** (`2,621/2,925 = 89.6%`) | Sum TTFT / Sum Decode | `644.90 s` / `90.08 s` | **`77.05 s`** / `90.46 s` | **`-567.85 s` TTFT (`-88.1%`)** | **`8.37×`** TTFT |
| **W3 4-Turn** (`128` gen tok) | Total Wall / Agg tok/s | `734.93 s` (`734.38–742.55 s`) · `0.174` | **`167.54 s`** (`166.59–168.44 s`) · **`0.764`** | **`-567.40 s` (`-77.2%`)** | **`4.39×`** |
| **W4 Conc=4** (`2,212/2,517 = 87.9%`) | Mean TTFT / Wall | `453.92 s` / `581.72 s` (`581.58–592.12 s`) | **`60.82 s`** / **`112.68 s`** (`112.06–126.85 s`) | **`-469.04 s` (`-80.6%`)** | **`5.16×`** |
| **W4 Conc=4** (`128` gen tok) | Aggregate tok/s | `0.220` (`0.216–0.220`) | **`1.136`** (`1.009–1.142`) | **`+0.916 tok/s` (`+416.4%`)** | **`5.16×`** |

---

## 3. Multi-Turn (`W3`) Per-Turn Partial-Hit Breakdown (Medians)

| Turn (Cached / Prompt) | 7B TTFT Off → On (Speedup) | 14B TTFT Off → On (Speedup) | 32B TTFT Off → On (Speedup) | Restore Overhead (`7B / 14B / 32B`) |
| :--- | :---: | :---: | :---: | :---: |
| **Turn 1 — Analyse** (`553 / 594`) | `32.96 s → 2.67 s` (`12.4×`) | `69.95 s → 5.81 s` (`12.0×`) | `127.06 s → 10.27 s` (`12.4×`) | `3.00 / 10.27 / 13.69 ms` |
| **Turn 2 — Explain** (`594 / 693`) | `39.11 s → 6.44 s` (`6.1×`) | `83.90 s → 13.95 s` (`6.0×`) | `151.25 s → 24.41 s` (`6.2×`) | `3.19 / 10.96 / 14.61 ms` |
| **Turn 3 — Modify** (`693 / 781`) | `45.12 s → 5.88 s` (`7.7×`) | `96.93 s → 12.97 s` (`7.5×`) | `173.09 s → 22.28 s` (`7.8×`) | `3.74 / 12.61 / 16.93 ms` |
| **Turn 4 — Review** (`781 / 857`) | `50.53 s → 5.36 s` (`9.4×`) | `108.36 s → 11.85 s` (`9.1×`) | `193.79 s → 19.91 s` (`9.7×`) | `4.13 / 14.33 / 19.01 ms` |

- Lookup overhead was `≤ 0.01 ms` across every single request on all three models.
- Copy-on-restore overhead scaled linearly with KV byte size (`~3–4 ms` on 7B, `~10–14 ms` on 14B, `~14–19 ms` on 32B) — `< 0.1%` of the `34–194 s` prefill time saved.
- Note on `W4` (`256 MiB` uniform budget): on **7B** (`28 KiB/tok`), all 8 entries fit comfortably (`148.8 MiB`), so `P_base` remained an **exact** hit (`90.7%` `W4` reuse, `5.74×` speedup). On **14B** (`96 KiB/tok`) and **32B** (`128 KiB/tok`), `W3` turns 1–4 evicted `P_base` under `256 MiB` while retaining the shared 553-token prefix, so all 4 `W4` sessions received **partial** hits (`87.9%` `W4` reuse, `5.13×–5.16×` speedup).

---

## 4. Cache Memory, Capacity Justification & `W5` Cache Pressure Results

- **W1–W4 capacity (`256 MiB/Pi` across all three models):** Chosen uniformly to keep total RSS well inside 8 GB Pi 5 RAM even on 32B (`5,546 MiB` peak HWM, `> 5.4 GiB` available RAM across all nodes).
- **W5 pressure caps (`32 / 80 / 96 MiB/Pi`):** Sized at `1.24×–1.50×` a single `621`-token prompt (`17.0 / 58.2 / 77.6 MiB`) so inserting a second unrelated `729`-token prompt (`19.9 / 68.3 / 91.1 MiB`) forces bounded LRU eviction and active-entry protection on every model.

| Model | `W5` Cap | Evictions (3 reps) | Active-Protected Skips (`ref_count > 0`) | Max Resident Cache | Post-Eviction Partial Hit TTFT (`554/623`) | Peak RSS Off → On HWM | Temp Range / Throttle | Max Swap Delta (`KiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **7B TP-4** | `32 MiB` | `4` (`4–4`) | `1` (`1–1`) | `19.9 MiB` (`≤ 32`) | `4.50 s` (`4.49–4.52 s`) | `1,196 → 1,345 MiB` (`+149`) | `58.7–63.1 °C` / `0x0` | `+52,096` |
| **14B TP-4** | `80 MiB` | `4` (`4–4`) | `1` (`1–1`) | `68.3 MiB` (`≤ 80`) | `9.67 s` (`9.62–9.81 s`) | `2,502 → 2,756 MiB` (`+254`) | `58.7–64.2 °C` / `0x0` | `+5,120` |
| **32B TP-4** | `96 MiB` | `4` (`4–4`) | `1` (`1–1`) | `91.1 MiB` (`≤ 96`) | `17.08 s` (`17.07–17.18 s`) | `5,314 → 5,546 MiB` (`+232`) | `59.8–66.4 °C` / `0x0` | `+324,656` *(32B Rep 1 cold load on `rpi58`)* |

---

## 5. Correctness, Isolation & Stability Verification

- **Token-ID parity:** **`90 / 90` paired request streams (`2,880` generated tokens across 7B, 14B, 32B × 3 reps × `W1–W4`) matched `EXACT 32/32` (`first_diff = -1`, zero divergences)** against their cache-disabled baseline.
- **Pilot checks (7B & 14B):** Verified distinct model/checkpoint/architecture/RoPE/FP32 fingerprints (`prefix_fp_selftest == true`), exact `kv_bytes_per_token` (`28,672` / `98,304` / `131,072 B`), mid-decode cancellation releasing borrowed references cleanly (`active=0`, `cancelled=1`, post-cancel `EXACT 32/32`), and clean restart with zero stale entries (`miss`, `EXACT 8/8`).
- **Active-entry protection:** Verified under both `W5` (all 3 models: `active_protected=1` on every rep) and `W3/W4` (14B `prot=6`, 32B `prot=7`): active entries with `ref_count > 0` were never evicted while in use.
- **Cluster stability:** Zero errors, zero throttling (`0x0` across every node and phase), `58.7–66.4 °C`, and `procs=CLEAN` on all 4 Pis after every server shutdown. *(Historical 32B `S0–S6` artefacts in `results/cpu32b_prefix_cache_20261214.*` remain preserved unchanged.)*

---

## 6. Limitations & Recommendation

### Limitations
1. **FP32 KV only in this prototype:** Cache capacity in tokens is `2×` smaller than with FP16 KV (`256 MiB` holds ~14× 621-tok prompts on 7B, ~4 on 14B, and ~3 on 32B). Porting FP16 KV into the prefix-cache daemon will double token capacity and halve restore memcpy time.
2. **Workload-dependent benefit:** Speedups apply strictly to repeated or overlapping token prefixes (system prompts, repository context, multi-turn chats, shared agent templates). Unique single-turn cold prompts (`W1`) see no speedup, and decode TPOT is unaffected.
3. **2.5 GbE link sensitivity:** During initial pilotbring-up, `rpi5d` momentarily negotiated `eth1=100M` (caught by `LINK_CHECK`); the benchmark harness now enforces `eth1=2500M` pre-flight.
4. **32B cold-start swap headroom:** On `rpi58` (tightest RAM node), 32B initial load pushed `~325 MiB` of idle OS background pages to swap before stabilizing cleanly; `256 MiB` is a sensible upper bound for 32B FP32 KV on 8 GB Pis.

### Recommendation
**Make KV prefix caching an opt-in feature for all three TP-4 models (`7B`, `14B`, and `32B`), rather than model-specific.**

- **Why all three models:** Every model gained the exact same **~99.5% TTFT reduction on exact hits (`175×–194×`)**, **~77% wall-time reduction on 4-turn coding sessions (`4.37×–4.39×`)**, and **~80–83% wall-time reduction on 4 concurrent shared-prefix sessions (`5.13×–5.74×`)**, with **zero cold-miss penalty**, **sub-20 ms restore overhead**, and **100% (`90/90`) exact token-ID parity**.
- **Recommended opt-in defaults per model (FP32 KV, 8 GB Pi 5):**
  - **7B TP-4:** `--prefix-cache-mib 256` (holds ~9,300 cached tokens/Pi; `< 1.4 GiB` peak RSS).
  - **14B TP-4:** `--prefix-cache-mib 256` to `512` (holds ~2,700–5,400 cached tokens/Pi; `< 3.0 GiB` peak RSS).
  - **32B TP-4:** `--prefix-cache-mib 256` (holds ~2,000 cached tokens/Pi; `~5.55 GiB` peak RSS — conservative cap preserves safe headroom on 8 GB Pis until FP16 KV is integrated).
- **Keep opt-in (`0` by default in production daemons)** until FP16 KV support is integrated and long-context (`4K/8K`) multi-turn sessions are validated.
