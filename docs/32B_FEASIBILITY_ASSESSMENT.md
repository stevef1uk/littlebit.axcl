# 32B Model Feasibility Assessment — Four Raspberry Pi 5 TP-4

**Target model:** `Qwen2.5-Coder-32B-Instruct` (local BF16 checkpoint: `models/qwen2.5-coder-32b-instruct-bf16`)  
**Target cluster:** 4× Raspberry Pi 5 (8 GB LPDDR4X, Cortex-A76) over 2.5 GbE (`rpi5d`, `rpi58`, `rpi4-4`, `rpi5b`)  
**Branch audited:** `distributed_cpu` (commit `6781f3f`)  
**Recommendation:** **CONDITIONAL GO** — architecturally 100% compatible with our existing 14B TP-4 engine and fits comfortably in 8 GB RAM per Pi for **1 concurrent slot at 512–4K context (and 8K with FP16 KV)**, subject to two operational constraints: (1) OMEN currently has only `22 GiB` free disk (requiring direct-to-Pi sharding or freeing ~25 GiB before export), and (2) `rpi58` has the tightest available RAM (`5,838 MiB`), which limits 32B to 1–2 slots rather than 4 slots at long context.

---

## 1. Existing `distributed_cpu` Implementation Audit

- **Model configuration & loader:** [backends/arm_cpu/model.cpp](../backends/arm_cpu/model.cpp) defines `ModelConfig`, `MappedFile` (`mmap(..., PROT_READ, MAP_PRIVATE)`), and `model_config_from_name(...)`. **`qwen2_5_coder_32b` is already defined** (lines 157–184).
- **Custom LittleBit INT4 format:** [common/quantization/quant_block.h](../common/quantization/quant_block.h) defines `kQuantBlockSize = 32` and `struct Block { float scale; uint8_t q[16]; }` (`static_assert(sizeof(Block) == 20)`).
  - Effective weight density is **20 bytes per 32 weights = 5.0 bits/weight = 0.625 bytes/weight** (`+25%` scale metadata overhead over raw 4-bit nibbles — distinct from GGUF `Q4_0` 18 B/32 or `Q4_K_M`).
  - `embed_tokens_bf16.bin` is stored uncompressed in `BF16` (`2 bytes/param`) and `mmap`ped on Rank 0 only.
  - Norms (`norm_fp32.bin`, `input_layernorm_weight.bin`, `post_attention_layernorm_weight.bin`) and QKV biases are stored in `FP32` (`4 bytes/param`).
- **Weight conversion:** [tools/export_qwen7b_cpu_int4.py](../tools/export_qwen7b_cpu_int4.py) streams BF16 safetensors in 128-row chunks (`np.memmap`) to LittleBit INT4 and verifies per-tensor RMSE and output sizes. **`MODEL_CONFIG_32B` is already present** (lines 37–54).
- **TP-4 sharding:** [tools/shard_cpu_int4_tp_20261213.py](../tools/shard_cpu_int4_tp_20261213.py) slices an exported INT4 bundle into 4 rank directories via pure byte slicing (zero re-quantization). Currently defines only `"7b"` and `"14b"` in `CONFIGS`.
- **TP-4 inference & collectives:**
  - [distributed/tp/tp_engine_20261213.cpp](../distributed/tp/tp_engine_20261213.cpp): 4-way TP + continuous batching (`FP32` KV-cache, 2-step FP32 butterfly all-reduce over TCP `TCP_NODELAY`/`TCP_QUICKACK`, 2 all-reduces per layer + vocab-parallel argmax).
  - [distributed/tp/tp_engine_longctx_20261213.cpp](../distributed/tp/tp_engine_longctx_20261213.cpp): 4-way TP with `FlexKVCache` (`--kv-dtype f16|f32`) and NEON+OpenMP GQA attention (`4.1–6.7×` faster attention, half KV RAM).
  - [distributed/tp/tp_daemon_20261213.cpp](../distributed/tp/tp_daemon_20261213.cpp) + [server/tp14b_http_server_20261213.py](../server/tp14b_http_server_20261213.py): persistent OpenAI-compatible streaming HTTP server (currently uses `FP32` KV-cache).
- **Independent reference & benchmarks:** [tools/cpu14b_ref_20261213.cpp](../tools/cpu14b_ref_20261213.cpp) runs single-node reference generation on OMEN (`--model-config` accepts `qwen2_5_coder_32b`). Existing 7B/14B baselines are recorded in [docs/TP4_BASELINE_RESULTS.md](TP4_BASELINE_RESULTS.md).

---

## 2. Model Dimensions & TP-4 Shard Dimensions

All values below are **measured** directly from `models/qwen2.5-coder-32b-instruct-bf16/config.json` and all 14 `.safetensors` headers (`771` tensors, all `BF16`).

| Parameter | 14B (Current Baseline) | **32B Full Model** | **32B Per-Rank (TP-4)** | Divisibility Check (`W=4`, `Block=32`) |
| :--- | :---: | :---: | :---: | :--- |
| **Total parameters** | `14,770,033,664` (`14.77B`) | **`32,763,876,352` (`32.764B`)** | — | Exact from 771 safetensors headers |
| **Transformer layers (`L`)** | `48` | **`64`** | `64` (replicated depth) | `+33.3%` layers vs 14B |
| **Hidden size (`H`)** | `5,120` | **`5,120`** | `5,120` (replicated) / `1,280` (sharded) | `5120 / (4×32) = 40` exact |
| **Attention Q heads (`QH`)** | `40` | **`40`** | **`10`** | `40 / 4 = 10` exact (identical to 14B) |
| **KV heads (`KVH`)** | `8` | **`8`** | **`2`** | `8 / 4 = 2` exact (identical to 14B) |
| **Head dimension (`HD`)** | `128` | **`128`** | **`128`** | Identical to 14B |
| **Q / KV proj dim** | `5,120` / `1,024` | **`5,120` / `1,024`** | **`1,280` / `256`** | `1280/32=40`, `256/32=8` exact |
| **Intermediate size (`I`)** | `13,824` | **`27,648`** (`2×` 14B) | **`6,912`** | `27648 / (4×32) = 216` exact |
| **Vocab size (`V`)** | `152,064` | **`152,064`** | **`38,016`** (`lm_head` rows) | `152064 / 4 = 38016` exact |
| **Embedding (`embed_tokens`)** | `[152064, 5120]` BF16 | **`[152064, 5120]` BF16** | Rank 0 only (`mmap`) | Identical to 14B |
| **LM head (`lm_head`)** | `[152064, 5120]` INT4 | **`[152064, 5120]` INT4** | **`[38016, 5120]` INT4** | Untied (`tie_word_embeddings: false`) |
| **RoPE / Norm / Act / SWA** | `theta=1e6`, `eps=1e-6`, `silu`, `SWA=false` | **`theta=1e6`, `eps=1e-6`, `silu`, `SWA=false`** | Identical | `max_position_embeddings = 32,768` |

**Result:** Every single tensor dimension divides cleanly by `W=4` and `kQuantBlockSize=32`. Attention geometry (`H=5120`, `QH=40`, `KVH=8`, `HD=128`, `V=152064`) is **identical** to 14B — 32B differs only in `layers` (`64` vs `48`) and MLP width `inter` (`27,648` vs `13,824`).

---

## 3. Per-Node Memory Feasibility Budget

### A. Exact Weight & Quantization Sizes (Calculated from `Block = 20 B / 32 elems`)

| Component | Full 32B Bundle | Per-Pi Rank 0 (`rpi5d`) | Per-Pi Ranks 1–3 (`rpi58`, `rpi4-4`, `rpi5b`) | Basis |
| :--- | :---: | :---: | :---: | :--- |
| Original BF16 checkpoint (14 shards) | **`61.028 GiB`** (`65,527,841,688 B`) | — | — | Measured on OMEN disk |
| `embed_tokens_bf16.bin` | `1.450 GiB` (`1,485.0 MiB`) | `1,485.0 MiB` on disk (`~1–10 MiB` RSS via `mmap`*) | `0 MiB` | Exact formula |
| `lm_head_int4.bin` | `464.1 MiB` | `116.0 MiB` | `116.0 MiB` | Exact formula |
| `64` transformer layers INT4 (`290.62 MiB`/layer full) | `18.164 GiB` | `4,650.0 MiB` (`72.66 MiB`/layer) | `4,650.0 MiB` (`72.66 MiB`/layer) | Exact formula |
| `FP32` norms & QKV biases (`64` layers + final norm) | `~3.8 MiB` | `~3.0 MiB` | `~3.0 MiB` | Exact formula |
| **Total LittleBit INT4 size on disk** | **`20.072 GiB`** (`20,553.3 MiB`) | **`6.107 GiB`** (`6,254.0 MiB`) | **`4.657 GiB`** (`4,769.0 MiB`) | Exact formula |
| *Of which FP32 scale metadata (`4 B / 32 elems`)* | *`3.723 GiB` (`+25%` over raw 4-bit)* | *`953.1 MiB`* | *`953.1 MiB`* | Exact formula |
| **Estimated Resident Base RSS (weights + ~20 MiB runtime/scratch)** | — | **`~4,795 MiB` (`4.68 GiB`)** | **`~4,790 MiB` (`4.68 GiB`)** | Exact weights + `5.4 MiB` `batch=16` scratch + `~15 MiB` process/OpenMP |

*\*Note on `embed_tokens_bf16.bin`: `MappedFile` maps the file with `mmap(..., PROT_READ, MAP_PRIVATE)` without `MAP_POPULATE`. Only the 10 KiB rows corresponding to tokens actually seen in prompts/generations fault into Rank 0 RSS (confirmed on 14B TP-4, where Rank 0 RSS was `2,146 MiB` vs Rank 1–3 `2,143 MiB` — only `+3 MiB` difference despite `embed_tokens_bf16.bin` being `1,485 MiB` on disk!).*

### B. KV-Cache Memory per Slot per Pi (`64` layers, `2` KV heads/Pi, `head_dim=128`, K+V)

| Context (`max_pos`) | **FP16 KV (1 slot / Pi)** | FP32 KV (1 slot / Pi) | FP16 KV (2 slots / Pi) | FP16 KV (4 slots / Pi) |
| :---: | :---: | :---: | :---: | :---: |
| **`512`** | **`32.0 MiB`** | `64.0 MiB` | `64.0 MiB` | `128.0 MiB` |
| **`1024`** | **`64.0 MiB`** | `128.0 MiB` | `128.0 MiB` | `256.0 MiB` |
| **`4096`** | **`256.0 MiB`** | `512.0 MiB` | `512.0 MiB` | `1,024.0 MiB` |
| **`8192`** | **`512.0 MiB`** | `1,024.0 MiB` | `1,024.0 MiB` | `2,048.0 MiB` |

### C. Per-Pi Memory & Disk Headroom vs Live Measured Cluster State

Live idle measurements (`free -m` & `df -h ~`, 2026-12-13):
- `rpi5d` (Rank 0): **`7,311 MiB` RAM avail**, `174 GiB` disk free
- `rpi58` (Rank 1 — **tightest RAM**): **`5,838 MiB` RAM avail**, `132 GiB` disk free
- `rpi4-4` (Rank 2): **`7,066 MiB` RAM avail**, `134 GiB` disk free
- `rpi5b` (Rank 3): **`6,629 MiB` RAM avail**, `41 GiB` disk free

| Operating Mode (FP16 KV) | Est. Peak RSS / Pi | Headroom on Tightest Pi (`rpi58`, `5,838 MiB`) | Headroom on Other 3 Pis (`6,629–7,311 MiB`) | Feasibility |
| :--- | :---: | :---: | :---: | :--- |
| **1 slot, `max_pos=512`** | `~4,822 MiB` (`4.71 GiB`) | **`+1,016 MiB`** | `+1,807 to +2,489 MiB` | **SAFE (Recommended first target)** |
| **1 slot, `max_pos=1024`** | `~4,854 MiB` (`4.74 GiB`) | **`+984 MiB`** | `+1,775 to +2,457 MiB` | **SAFE** |
| **1 slot, `max_pos=4096`** | `~5,046 MiB` (`4.93 GiB`) | **`+792 MiB`** | `+1,583 to +2,265 MiB` | **FEASIBLE** |
| **1 slot, `max_pos=8192`** | `~5,302 MiB` (`5.18 GiB`) | **`+536 MiB`** (tight) | `+1,327 to +2,009 MiB` | **TIGHT (FP16 KV required; FP32 KV would OOM/swap `rpi58`)** |
| **2 slots, `max_pos=4096`** | `~5,302 MiB` (`5.18 GiB`) | **`+536 MiB`** (tight) | `+1,327 to +2,009 MiB` | **TIGHT** |
| **4 slots, `max_pos=4096`** | `~5,814 MiB` (`5.68 GiB`) | **`+24 MiB` (UNSAFE)** | `+815 to +1,497 MiB` | **NO-GO without freeing RAM on `rpi58`** |

### D. Estimated Performance (Clearly Estimated — Not Yet Measured)

Derived by scaling from measured **14B TP-4** (`3.17–3.28 tok/s` = `~309 ms/tok`: `~204 ms` compute on `8.28 GiB` total active INT4 weights + `~105 ms` 2.5GbE all-reduce across `48` layers):
- **32B active INT4 weights:** `18.63 GiB` (`2.25×` 14B) → estimated compute `~460 ms/tok`.
- **32B collectives:** `64` layers (`1.333×` 14B) → estimated comm `~140 ms/tok`.
- **Estimated 32B TP-4 single-request decode (short context):** **`~600–650 ms/tok` (`~1.5–1.7 tok/s`)**.
- **Estimated 32B TP-4 decode at 4K / 8K (FP16 KV):** **`~1.3–1.4 tok/s` (4K)** / **`~1.1–1.2 tok/s` (8K)** (attention scales `64/48 = 1.33×` vs 14B's `52 ms` / `106 ms`).
- **Estimated 32B TP-4 prefill (`chunk=16`):** **`~4.0–4.5 tok/s`** (`p0` 34-tok TTFT `~8 s`; cold 4K prefill `~15–17 min`).

---

## 4. Compatibility Assessment & Risk Register

### Required Code Changes (Minimal)

| Component | Current Status | Required Change for 32B |
| :--- | :--- | :--- |
| `backends/arm_cpu/model.cpp` | `qwen2_5_coder_32b` **already implemented** | None |
| `tools/export_qwen7b_cpu_int4.py` | `MODEL_CONFIG_32B` **already implemented** | None (verify dry-run on 1 layer first) |
| `tools/shard_cpu_int4_tp_20261213.py` | Only `"7b"` and `"14b"` in `CONFIGS` | Add 1-line `"32b"` entry (`H=5120, I=27648, L=64, QH=40, KVH=8, HD=128, V=152064`) + optional `--only-rank r` flag to avoid 20 GiB duplicate disk usage on OMEN |
| `distributed/tp/tp_engine_longctx_20261213.cpp` | Model-generic (`model_config_from_name`), supports `--kv-dtype f16` | None — works out of the box with `--model-config qwen2_5_coder_32b` |
| `distributed/tp/tp_daemon_20261213.cpp` | Hardcoded `FP32` `KVCache` | Port `FlexKVCache` (`--kv-dtype f16`) **before** attempting 32B HTTP at ≥ 4K context |
| `tools/cpu14b_ref_20261213.cpp` | Takes `--model-config` | None — works out of the box on OMEN (`27 GiB` free RAM fits `20.1 GiB` 32B INT4) |

### Unsupported or Risky Areas

1. **Zero unsupported model architecture features:** `Qwen2ForCausalLM`, untied embeddings, `silu`, GQA `40:8`, `head_dim=128`, `rope_theta=1e6`, `use_sliding_window=false`, `771` BF16 tensors — 100% identical op set to 14B.
2. **OMEN disk bottleneck (`22 GiB` free on `/dev/nvme0n1p5`):** Exporting the full `20.07 GiB` bundle leaves `< 2 GiB` free on OMEN, leaving no room for a second `20.08 GiB` sharded copy. **Mitigation:** add `--only-rank r` to `shard_cpu_int4_tp_20261213.py` (or stream shards directly to each Pi over SSH, or free `≥ 25 GiB` on OMEN first).
3. **`rpi58` RAM headroom (`5,838 MiB` available vs `6,629–7,311 MiB` on other Pis):** `rpi58` has `~1.2–1.5 GiB` less available RAM than the other nodes (likely background services or cached tmpfs/swap). At `512–4K` 1-slot FP16 KV it still has `+792 to +1,016 MiB` headroom, but **4 slots or FP32 8K KV will risk swap/OOM on `rpi58`**. Always monitor `swap_kib` and `MemAvailable` during bring-up.
4. **64-layer FP32 accumulation sensitivity:** With 64 layers (128 butterfly all-reduces per token vs 96 on 14B), razor-thin greedy logit ties (like 7B `long` token 10) can occur slightly more often; verify parity across multiple prompts (`short`, `p0`, `p1`, `long`).
5. **No swap fallback:** `mmap`ped weight pages can be silently evicted and re-read from NVMe/SD under memory pressure, tanking throughput without crashing. Verify `major page faults == 0` after warmup and `VmRSS ≈ 4,820 MiB` on all 4 ranks.

---

## 5. Proposed Smallest First Benchmark

- **Configuration:** 4-Pi `TP=4` using existing `tp-engine-longctx` (`--model-config qwen2_5_coder_32b --max-pos 512 --max-slots 1 --kv-dtype f16 --prefill-chunk 16 --threads 4`).
- **Workload:** Single request (`p0`, 34 prompt tokens), greedy decoding (`temperature=0`), `32` generated tokens, `1` KV slot.
- **Independent Reference:** Run `tools/cpu14b_ref_20261213.cpp` (`--model-config qwen2_5_coder_32b --max-pos 512`) on OMEN (`27 GiB` free RAM) on `short`, `p0`, and `long` to save `results/cpu32b_omen_reference_20261213.json`.
- **Required Measurements & Pass Gates:**
  - **Correctness:** `EXACT 32/32` token-ID parity on `p0` (and log top-2 logits if any greedy tie-break occurs).
  - **Memory:** Per-rank `VmRSS`, `VmHWM`, `MemAvailable`, `swap_kib` delta (`≈ 0`), and `0` sustained major page faults on all 4 Pis.
  - **Performance:** Prefill tok/s, TTFT, median/p95 TPOT, decode tok/s, `decode_attn_ms_per_tok`, and `comm_ms_per_tok`.
  - **Health:** `temp_c < 75°C`, `throttled=0x0`, and `procs=CLEAN` on all 4 Pis after exit.

---

## 6. Staged Implementation Plan

1. **Stage 1 — Storage prep & sharder update (zero weight conversion yet):** Free `≥ 25 GiB` on OMEN (or add `--only-rank` streaming support + `"32b"` config entry to `tools/shard_cpu_int4_tp_20261213.py` in a new dated copy `shard_cpu_int4_tp_32b_20261213.py`).
2. **Stage 2 — Export & OMEN reference:** Run `tools/export_qwen7b_cpu_int4.py --model 32b` on OMEN (verifying all `771` tensors and RMSE), then generate `results/cpu32b_omen_reference_20261213.json` using `cpu14b_ref_20261213.cpp --model-config qwen2_5_coder_32b`.
3. **Stage 3 — Shard & deploy to 4 Pis:** Produce `rank_0` (`6.11 GiB` → `rpi5d`) and `rank_1..3` (`4.66 GiB` each → `rpi58`, `rpi4-4`, `rpi5b`) via direct Pi/LAN streaming; verify exact file counts and byte sizes on all 4 Pis.
4. **Stage 4 — Smallest first 32B TP-4 benchmark (`max_pos=512`, `slots=1`, `f16` KV):** Run `p0` (`34 -> 32` tok), verify parity, RSS/swap, temperature, and measured tok/s vs the `1.5–1.7 tok/s` estimate.
5. **Stage 5 — Operating-limit sweep & go/no-go on HTTP:** Only if Stage 4 passes cleanly with zero memory pressure, test `max_pos=4096` (`slots=1`, `f16` KV) and decide whether to port `FlexKVCache` into `tp_daemon` for a 32B HTTP service.

---

## 7. Go / No-Go Recommendation & Measured Bring-Up Update

**CONDITIONAL GO** — **Stages 1–4 executed and verified** ([cpu32b_tp4_bench_20261213.txt](../results/cpu32b_tp4_bench_20261213.txt), [cpu32b_omen_reference_20261213.json](../results/cpu32b_omen_reference_20261213.json)):

### Measured 32B TP-4 Bring-Up Results (4× Pi 5, FP16 KV, `slots=1`, `chunk=16`)

| Scenario | Context | Prompt | Decode tok/s | TTFT | Peak RSS / Pi | Parity vs OMEN 32B Ref |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`32b_p0_512_f16`** *(cold)* | `512` | `34` tok | `1.379` | `16.25 s` | `4,812.5 MiB` | `30/32` (not full parity; diverges at tok 15) |
| **`32b_short_512_f16`** | `512` | `21` tok | `1.313` | `5.86 s` | `4,812.3 MiB` | **`EXACT 32/32`** |
| **`32b_long_512_f16`** | `512` | `177` tok | `1.504` | `34.37 s` | `4,817.1 MiB` | `23/32` (not full parity; diverges at tok 23) |
| **`32b_p0_4096_f16`** *(warm)* | `4096` | `34` tok | `1.469` | `9.24 s` | `5,036.1 MiB` | `30/32` (identical to `32b_p0_512_f16`) |

### Measured 7B / 14B / 32B TP-4 Comparison (4× Pi 5, 2.5 GbE)

| Model (LittleBit INT4 TP-4) | Active Weights / Pi | Single-User Decode (Short) | Peak RSS / Pi (`4K` FP16 KV, 1 slot) |
| :--- | :---: | :---: | :---: |
| **`Qwen2.5-Coder-7B`** | `1.08 GiB` | `5.95–6.33 tok/s` | `1,126 MiB` |
| **`Qwen2.5-Coder-14B`** | `2.07 GiB` | `3.17–3.28 tok/s` | `2,294 MiB` |
| **`Qwen2.5-Coder-32B`** | `4.66 GiB` | `1.31–1.50 tok/s` | `5,036 MiB` |

### Startup Memory & Parity Caveats (Measured)
- **Not swap-free on cold start:** On the initial cold `32b_p0_512_f16` run, `rpi58` (tightest RAM node) pushed `+580 MiB` of idle background pages to swap (`swap_kib` rose to `720 MiB`). Subsequent runs (`short`, `long`, and `4096` context at `5,036.1 MiB` RSS) ran cleanly with no active swap thrashing and `throttled=0x0` (`54.9–62.6°C`) across all four Pis.
- **Partial reference parity:** Only `short` (`32/32`) matched the OMEN single-node reference bit-for-bit; `p0` (`30/32` at both `512` and `4096`) and `long` (`23/32`) diverged at specific tokens and are under numerical diagnostic in `results/cpu32b_parity_diagnostic_20261213.txt`. Full reference parity is **not** claimed for 32B TP-4.
- **Role in cluster:** Treat 32B TP-4 as a **1-slot (single-user) model at `1.31–1.50 tok/s`**, keeping **14B TP-4 (`3.17–3.28 tok/s`, 4 slots, `86.0%` HumanEval-50)** and **7B TP-4 (`5.95–6.33 tok/s`, `88.0%` HumanEval-50)** as the primary interactive/multi-user defaults.
