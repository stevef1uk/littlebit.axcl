# 32B TP-4 Exact-Prefix KV Caching Experiment (`2026-12-14`)

## Setup
- **Model:** `Qwen2.5-Coder-32B-Instruct` LittleBit INT4 (`qwen2_5_coder_32b`), 4× Raspberry Pi 5 (8 GB) over 2.5 GbE (`rpi5d`, `rpi58`, `rpi4-4`, `rpi5b`)
- **Serving config (unchanged from baseline):** FP32 KV, `max_pos=1024`, `max_slots=4`, `prefill_chunk=8`, `max_batch_tokens=8`, SRPF scheduler, greedy decoding, OpenAI-compatible SSE HTTP interface
- **Isolated implementation (production defaults untouched):**
  - Daemon: `distributed/tp/tp_daemon_prefixcache_20261214.cpp` (`tp-daemon-prefixcache`)
  - HTTP wrapper: `server/tp_prefixcache_http_server_20261214.py`
  - Benchmark script: `results/cpu32b_prefix_cache_20261214.py`
  - Raw logs & data: `results/cpu32b_prefix_cache_20261214.txt`, `results/cpu32b_prefix_cache_20261214.jsonl`

## Architecture Summary
- **Token-ID prefix matching (exact & partial):** Matches longest exact token-ID prefix across cached entries with `reuse_len < prompt.size()` so the final prompt token always computes fresh logits with exact position IDs and attention state.
- **Lockstep 4-rank collectives:** `StepHeader` ops `kOpCacheInsert`, `kOpCacheRestore`, `kOpCacheEvict` keep all 4 TP ranks synchronized.
- **Safe concurrency & cancellation:** Copy-on-restore into each request's private KV slot prevents concurrent requests from corrupting shared KV state. Per-entry `ref_count` protects active entries from eviction and is decremented safely on both completion and cancellation.
- **Config guard & bounded LRU:** `cfg_fingerprint` prevents reuse across incompatible model/config settings. Memory is strictly bounded per Pi by `LITTLEBIT_PREFIX_CACHE_MIB` (`128 KiB/token` per Pi for 32B FP32 KV).

## Measured Results

Shared coding repository prefix: `552` tokens (`P_base=621`, `P_partial_1=625`, `P_partial_2=623`, `P_partial_3=648`, `P_partial_4=599`, unrelated `P_other=729`). `32` generated tokens (`S0–S5`), `8` generated tokens (`S6`).

| Scenario | Request | Hit Type | Reused / Prompt | TTFT | Prefill | Decode TPOT | Complete | Cache (MiB / entries / evict) | Parity vs Uncached |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| **S0 Uncached** (`0 MiB`) | `S0_unc_base` | `miss` | `0 / 621` | **135.29 s** | 135.28 s | 709.3 ms | **157.28 s** | `0.0 / 0 / 0` | reference |
| **S0 Uncached** (`0 MiB`) | `S0_unc_part1` | `miss` | `0 / 625` | **133.92 s** | 133.90 s | 696.6 ms | **155.51 s** | `0.0 / 0 / 0` | reference |
| **S1 Cold miss** (`256 MiB`) | `S1_cold_base` | `miss` | `0 / 621` | **133.31 s** | 133.29 s | 710.2 ms | **155.32 s** | `77.6 / 1 / 0` | **EXACT 32/32** |
| **S2 Warm exact** (`256 MiB`) | `S2_warm_exact` | `exact` | `620 / 621` | **0.74 s** (**182.8×**) | 0.71 s | 700.6 ms | **22.46 s** (**7.0×**) | `77.6 / 1 / 0` | **EXACT 32/32** |
| **S3 Warm partial** (`256 MiB`) | `S3_warm_partial` | `partial` | `554 / 625` | **17.33 s** (**7.7×**) | 17.30 s | 706.3 ms | **39.22 s** (**4.0×**) | `155.8 / 2 / 0` | **EXACT 32/32** |
| **S4 Conc=4 shared** (`256 MiB`) | `S4_c4_base` | `exact` | `620 / 621` | **1.96 s** | 1.84 s | 1,826.6 ms | 58.58 s | `236.8 / 3 / 1` | **EXACT 32/32** |
| **S4 Conc=4 shared** (`256 MiB`) | `S4_c4_part1` | `exact` | `624 / 625` | **1.96 s** | 1.84 s | 1,826.6 ms | 58.58 s | `236.8 / 3 / 1` | **EXACT 32/32** |
| **S4 Conc=4 shared** (`256 MiB`) | `S4_c4_part2` | `partial` | `554 / 623` | **25.75 s** | 25.64 s | 1,390.5 ms | 68.85 s | `236.8 / 3 / 1` | — |
| **S4 Conc=4 shared** (`256 MiB`) | `S4_c4_part3` | `partial` | `554 / 648` | **56.35 s** | 48.88 s | 766.7 ms | 80.11 s | `236.8 / 3 / 1` | — |
| **S5 Cancel + verify** (`256 MiB`) | `S5_post_cancel` | `partial` | `554 / 621` | **16.26 s** | 16.23 s | 703.8 ms | **38.07 s** | `233.5 / 3 / 3` | **EXACT 32/32** |
| **S6 LRU eviction** (`96 MiB`) | `S6_fill_1` | `miss` | `0 / 621` | 133.49 s | 133.48 s | 703.7 ms | 138.42 s | `77.6 / 1 / 0` | — |
| **S6 LRU eviction** (`96 MiB`) | `S6_evict_2` | `miss` | `0 / 729` | 159.32 s | 159.31 s | 710.0 ms | 164.29 s | `91.1 / 1 / 1` | — |

- **S4 aggregate throughput:** `128` generated tokens across 4 concurrent ~625-token prompts in **80.12 s** (**1.598 agg tok/s**).
- **S5 cancellation:** Mid-decode client disconnect on `P_partial_4` (using shared 554-token cached prefix) cleanly released the slot (`active=0`, `cancelled=1`) with intact shared KV and `EXACT 32/32` post-cancel parity.
- **S6 LRU eviction:** Under a strict `96 MiB` budget, inserting `P_other` (`729` tok = `91.1 MiB`) cleanly evicted `P_base` (`77.6 MiB`), keeping resident cache at `91.1 MiB <= 96.0 MiB` (`evictions=1`, `entries=1`).

## Cluster Health (All 4 Pis)
- **Peak RSS:** `5,303 MiB` uncached → `5,542 MiB` max with `236.8 MiB` cached (`+239 MiB`, matching the exact `128 KiB/token` FP32 KV cache footprint).
- **Available RAM:** `5,429–6,652 MiB` remaining at peak across all 4 nodes.
- **Swap deltas:** `-11,088 KiB` to `+16,208 KiB` across the 16.4-minute run (minimal background OS page movement, zero thrashing).
- **Thermal / Power:** `58.7–64.2 °C`, `throttle=0x0` on all 4 Pis across every phase.
- **Shutdown:** `procs=CLEAN` on all 4 Pis after every server teardown (`S0`, `S1–S5`, `S6`).

## Conclusion
Exact- and partial-prefix KV caching on 32B TP-4 delivers **182.8× faster TTFT** (`135.29 s → 0.74 s`, **7.0× faster completion**) on identical prefixes and **7.7× faster TTFT** (`133.92 s → 17.33 s`, **4.0× faster completion**) on 89% shared coding prefixes with **zero cold-miss overhead**, **100% exact token-ID parity** (`EXACT 32/32` on all verified cached runs), safe 4-way concurrent reuse, safe cancellation, and bounded LRU memory.
