# LittleBit Distributed CPU (`distributed_cpu` branch)

**Run quantized `Qwen2.5-Coder-7B-Instruct`, `Qwen2.5-Coder-14B-Instruct`, and `Qwen2.5-Coder-32B-Instruct` across a cluster of four Raspberry Pi 5 (8 GB) nodes over 2.5 GbE — CPU-only, no GPU or NPU required.**

This branch is a CPU-only distributed inference cluster built on custom LittleBit INT4 weights, ARM NEON dot-product kernels, continuous batching, and 4-way Tensor Parallelism (`TP=4`) with an OpenAI-compatible streaming HTTP API. *(The earlier single-Pi AX8850 NPU work lives on the original branch; no native binary arithmetic or full sub-bit model is claimed.)*

## Headline Measured Results (4× Raspberry Pi 5 8 GB, 2.5 GbE)

| Engine & Model | Mode | HumanEval-50 (`pass@1`) | Single-Request Decode | 4-Req / 8-Req Aggregate | 4K / 8K Decode (FP16 KV) | Peak RSS / Pi |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **32B TP-4** (`Qwen2.5-Coder-32B` INT4) | 4-way Tensor Parallel + Continuous Batching + HTTP | **`45/50 (90.0%)`** *(`conc=1`, `max_pos=1024`)* | **`1.47–1.52 tok/s`** (`~658–662 ms` TPOT) | **`2.27 tok/s`** (4 reqs HTTP, `2.00×` vs `conc=1`) | `4K` verified (`5.04 GiB` RSS, 1 slot) | `4.8 GiB` (512) · `5.3 GiB` (1K×4 slots) |
| **14B TP-4** (`Qwen2.5-Coder-14B` INT4) | 4-way Tensor Parallel + Continuous Batching + HTTP | **`43/50 (86.0%)`** *(vs `89.6%` BF16)* | **`3.17–3.28 tok/s`** (`~305–311 ms` TPOT) | **`4.47 tok/s`** (4 reqs, HTTP `4.46 tok/s`) | **`2.62 tok/s`** (4K) / **`2.25 tok/s`** (8K) | `2.3 GiB` (512) · `3.6 GiB` (8K×4 slots) |
| **7B TP-4** (`Qwen2.5-Coder-7B` INT4) | 4-way Tensor Parallel + Continuous Batching + HTTP | **`44/50 (88.0%)`** *(vs `88.4%` BF16)* | **`5.95–6.33 tok/s`** (`~155–166 ms` TPOT) | **`8.90 tok/s`** (4 reqs) | **`5.66 tok/s`** (4K) / **`5.06 tok/s`** (8K) | `1.1 GiB` (512–8K) |
| **7B Pipeline** (`Qwen2.5-Coder-7B` INT4) | 2 Replicas × 2-Stage Pipeline (Depth 2) + SRPF + HTTP | *Same 7B INT4 weights* | `1.89 tok/s` (`~403 ms` TPOT) | **`9.67 tok/s`** (8 reqs) · `6.27 tok/s` sustained | 512 baseline | `~1.8 GiB` |

*All cluster runs verified `throttled=0x0`, `51–66°C`, and clean 4-node shutdown. 7B and 14B ran without swap pressure; 32B cold start pushed `~580 MiB` of idle background pages to swap on `rpi58` before subsequent runs (`short`, `long`, `4K`) ran cleanly (full reference parity is not claimed on 32B — see [TP-4 baseline results](docs/TP4_BASELINE_RESULTS.md#6-32b-tp-4-bring-up-results-qwen25-coder-32b-instruct-3276b-params)).*

## Project Status & Operating Limits

- **Working today:**
  - **14B TP-4 OpenAI-compatible HTTP server** (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, SSE streaming, disconnect/explicit cancellation, queue backpressure `429`, clean 4-rank shutdown & restart with `< 1%` HTTP overhead).
  - **7B Pipeline OpenAI-compatible HTTP server** (highest aggregate multi-user throughput: `9.67 tok/s` at 8 concurrent clients, SRPF prefill fairness).
  - **4K & 8K FP16 KV-cache TP-4 engine** (`tp_engine_longctx_20261213.cpp`) verified with exact long-range needle retrieval across 7,680 tokens on both 7B and 14B.
- **Measured operating limits & recommended TP-4 defaults:**
  - **RAM is comfortable:** FP16 KV sharded across 4 Pis fits 4 simultaneous 8K slots on 14B in `3.64 GiB` RSS/Pi (`> 4 GiB` headroom), and 32B fits 4 simultaneous 1K FP32 KV slots in `5.32 GiB` RSS/Pi with `≤ +4 MiB` swap delta and zero throttling.
  - **Recommended default across 7B, 14B, and 32B TP-4: `prefill_chunk=8, max_batch_tokens=8`.** Controlled `16 / 8 / 4` sweeps across all three models proved `chunk=8` cuts decode-during-prefill stalls and mixed interactive completion nearly in **half (`-47% to -51%`)** for only **`-2.1% to -3.2%`** mixed aggregate throughput cost (because `int4_matmul_reuse` already tiles internally at `batch ≤ 8` for Cortex-A76 L1D), with `72/72` `EXACT` cross-chunk token parity.
  - **Cold long-context prefill remains the UX ceiling:** full cold prefill takes `3.5 min` (7B 4K), `7.6 min` (14B 4K), `8.2 min` (7B 8K), and `19.9 min` (14B 8K).
- **Experimental results (opt-in, production defaults untouched):**
  - **7B / 14B / 32B TP-4 KV Prefix Caching:** Across 3 paired reps per model (`FP32 KV`, `chunk=8`), exact hits cut TTFT `175×–194×` (`-99.5%`), 4-turn coding sessions ran `4.37×–4.39×` faster (`-148 s` to `-567 s`), and 4 concurrent shared-prefix sessions ran `5.13×–5.74×` faster (`90/90` `EXACT 32/32` parity, `throttled=0x0`); benchmark-specific to overlapping prefixes, recommended as an opt-in feature for all three models. See [Three-Model KV Prefix Cache Benchmark](docs/TP4_BASELINE_RESULTS.md#experimental-three-model-tp-4-kv-prefix-cache-benchmark-7b--14b--32b-3-paired-reps).
  - **TP-4 Inference Speed Optimisation Campaign (2026-12-28, `exp/speed-opt-20261228`):** Evaluated speculative decoding (`draft05b` vs N-gram), chunked all-reduce overlap, exact-parity Hybrid INT4 NEON kernels (`-ffp-contract=off`), Q8 GQA INT8 SDOT KV-cache (`512–8K`), and scheduling (`conc=1..8`). Combining **Hybrid INT4 + workload-aware `draft05b` (`7B: K=2`, `14B: K=3`, active when `conc==1`) + opt-in Q8 GQA** reached **`6.93–7.05 tok/s`** (`+25–40%`, TTFT `-29%`) on 7B and **`4.53–4.58 tok/s`** (`+60–62%`, 8K decode **`+21.8%`** / `-187 MiB`/Pi) on 14B with **100% `EXACT` parity** and `throttled=0x0`. Chunked all-reduce overlap (`-7.6% to -32.9%`) and N-gram drafting were rejected; `prefill_chunk=8, max_batch_tokens=8` was re-confirmed optimal through `conc=8`. See [TP-4 Speed Optimisation Report](docs/TP4_SPEED_OPTIMISATION_REPORT_20261228.md) and [Production Integration Guide](docs/TP4_PROD_INTEGRATION_GUIDE_20261228.md).
- **Next engineering priorities:**
  1. Review and apply the opt-in production integration patch ([tp4_prod_integration_20261228.patch](patches/tp4_prod_integration_20261228.patch): Exact-Parity Hybrid INT4 kernel + workload-aware `draft05b` `7B: K=2 / 14B: K=3` + opt-in `--kv-mode q8_gqa`), and overlap `draft->prefill()` with target prefill.
  2. Run 4K–8K HumanEval / needle-in-a-haystack validation for Q8 GQA before considering it as a long-context default.

## Documentation

- [Architecture](docs/ARCHITECTURE.md): how the 4-way TP engine, 7B depth-2 pipeline, NEON INT4 kernels, and FP16 KV-cache work.
- [Reproducible TP-4 Baseline & Results](docs/TP4_BASELINE_RESULTS.md): full measured tables (7B / 14B / 32B, 512 / 4K / 8K, HumanEval-50, HTTP acceptance & restart, 7B token-10 logit diagnostic) and raw log index.
- [TP-4 Speed Optimisation Report (2026-12-28)](docs/TP4_SPEED_OPTIMISATION_REPORT_20261228.md): ranked results across all 5 speed experiments, 5-repeat validation, concurrency/transition tests, and 5-configuration ablation tables.
- [TP-4 Production Integration Guide](docs/TP4_PROD_INTEGRATION_GUIDE_20261228.md): file-by-file patch summary, build/deploy commands, exact-parity regression tests, and rollback steps.
- [32B Feasibility Assessment](docs/32B_FEASIBILITY_ASSESSMENT.md): checkpoint metadata, TP-4 shard dimensions, per-Pi memory budget, and risk register.
- [Usage & API](docs/USAGE.md): starting the 14B TP-4 and 7B pipeline HTTP servers and streaming examples.
- [Licensing & Attribution](docs/LICENSES.md): Apache-2.0 for independently authored code; upstream Samsung LittleBit (CC BY-NC 4.0) and Qwen (Apache-2.0) attributions. No model weights or vendor binaries are shipped in this repository.
