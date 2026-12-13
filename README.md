# LittleBit Distributed CPU (`distributed_cpu` branch)

**Run quantized `Qwen2.5-Coder-7B-Instruct` and `Qwen2.5-Coder-14B-Instruct` across a cluster of four Raspberry Pi 5 (8 GB) nodes over 2.5 GbE — CPU-only, no GPU or NPU required.**

This branch is a CPU-only distributed inference cluster built on custom LittleBit INT4 weights, ARM NEON dot-product kernels, continuous batching, and 4-way Tensor Parallelism (`TP=4`) with an OpenAI-compatible streaming HTTP API. *(The earlier single-Pi AX8850 NPU work lives on the original branch; no native binary arithmetic or full sub-bit model is claimed.)*

## Headline Measured Results (4× Raspberry Pi 5 8 GB, 2.5 GbE)

| Engine & Model | Mode | Single-Request Decode | 4-Req / 8-Req Aggregate | 4K / 8K Decode (FP16 KV) | Peak RSS / Pi | Correctness |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **14B TP-4** (`Qwen2.5-Coder-14B` INT4) | 4-way Tensor Parallel + Continuous Batching + HTTP | **`3.17–3.28 tok/s`** (`~305–311 ms` TPOT) | **`4.47 tok/s`** (4 reqs, HTTP `4.46 tok/s`) | **`2.62 tok/s`** (4K) / **`2.25 tok/s`** (8K) | `2.3 GiB` (512) · `3.6 GiB` (8K×4 slots) | **EXACT 32/32** vs OMEN ref (all 9 streams + restart) |
| **7B TP-4** (`Qwen2.5-Coder-7B` INT4) | 4-way Tensor Parallel + Continuous Batching | **`5.95–6.33 tok/s`** (`~155–166 ms` TPOT) | **`8.90 tok/s`** (4 reqs) | **`5.66 tok/s`** (4K) / **`5.06 tok/s`** (8K) | `1.1 GiB` (512–8K) | **EXACT 32/32** (`p0..p3`, `f32`/`f16` KV; see [token-10 note](docs/TP4_BASELINE_RESULTS.md#7b-long-prompt-token-10-diagnostic)) |
| **7B Pipeline** (`Qwen2.5-Coder-7B` INT4) | 2 Replicas × 2-Stage Pipeline (Depth 2) + SRPF + HTTP | `1.89 tok/s` (`~403 ms` TPOT) | **`9.67 tok/s`** (8 reqs) · `6.27 tok/s` sustained | 512 baseline | `~1.8 GiB` | **EXACT 32/32** (100% parity across acceptance + sustained runs) |

*All cluster runs verified `throttled=0x0`, `51–66°C`, zero swap pressure, and clean 4-node shutdown.*

## Project Status & Operating Limits

- **Working today:**
  - **14B TP-4 OpenAI-compatible HTTP server** (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, SSE streaming, disconnect/explicit cancellation, queue backpressure `429`, clean 4-rank shutdown & restart with `< 1%` HTTP overhead).
  - **7B Pipeline OpenAI-compatible HTTP server** (highest aggregate multi-user throughput: `9.67 tok/s` at 8 concurrent clients, SRPF prefill fairness).
  - **4K & 8K FP16 KV-cache TP-4 engine** (`tp_engine_longctx_20261213.cpp`) verified with exact long-range needle retrieval across 7,680 tokens on both 7B and 14B.
- **Measured operating limits:**
  - **RAM is comfortable:** FP16 KV sharded across 4 Pis fits 4 simultaneous 8K slots on 14B in `3.64 GiB` RSS/Pi (`> 4 GiB` headroom).
  - **Cold long-context prefill is the practical ceiling:** full cold prefill takes `3.5 min` (7B 4K), `7.6 min` (14B 4K), `8.2 min` (7B 8K), and `19.9 min` (14B 8K) at `chunk=16`.
- **Next engineering priorities:**
  1. Port FP16 KV (`max_pos=4096|8192`) + **KV prefix caching / session reuse** into the live 14B TP-4 HTTP daemon so multi-turn coding sessions avoid cold re-prefill.
  2. Explore compute/communication overlap for TP-4 collectives.

## Documentation

- [Architecture](docs/ARCHITECTURE.md): how the 4-way TP engine, 7B depth-2 pipeline, NEON INT4 kernels, and FP16 KV-cache work.
- [Reproducible TP-4 Baseline & Results](docs/TP4_BASELINE_RESULTS.md): full measured tables (512 / 4K / 8K, HTTP acceptance & restart, 7B token-10 logit diagnostic) and raw log index.
- [Usage & API](docs/USAGE.md): starting the 14B TP-4 and 7B pipeline HTTP servers and streaming examples.
- [Licensing & Attribution](docs/LICENSES.md): Apache-2.0 for independently authored code; upstream Samsung LittleBit (CC BY-NC 4.0) and Qwen (Apache-2.0) attributions. No model weights or vendor binaries are shipped in this repository.
