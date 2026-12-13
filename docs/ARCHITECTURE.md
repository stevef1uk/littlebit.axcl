# Architecture — Four-Pi Distributed CPU Inference

## Cluster Hardware

- **Compute nodes:** 4× Raspberry Pi 5 (8 GB LPDDR4X, Cortex-A76 quad-core ARMv8.2-A with `+fp16+dotprod`).
  - `rpi5d` (`192.168.10.6`, rank 0), `rpi58` (`192.168.10.3`, rank 1), `rpi4-4` (`192.168.10.4`, rank 2), `rpi5b` (`192.168.10.2`, rank 3).
- **Interconnect:** 2.5 GbE wired switch (`TCP_NODELAY` + `TCP_QUICKACK`).
- **Measured Pi 5 DRAM ceiling:** `13.42 GB/s` (1 thread) / `12.08 GB/s` (4 threads). The single-token NEON INT4 matvec (`int4_matmul_bn`) already reaches `11.61–11.93 GB/s` (96–99% of physical LPDDR4X bandwidth), meaning single-node decode is strictly memory-bandwidth bound.

## Two Complementary Distributed Engines

### 1. Model-Generic 4-Way Tensor Parallelism (`TP=4`) — Best Single-Request Speed & 14B Support
- **Source:** [tp_engine_20261213.cpp](distributed/tp/tp_engine_20261213.cpp), [tp_daemon_20261213.cpp](distributed/tp/tp_daemon_20261213.cpp), [tp_engine_longctx_20261213.cpp](distributed/tp/tp_engine_longctx_20261213.cpp), [tp14b_http_server_20261213.py](server/tp14b_http_server_20261213.py).
- **How it works:** Every transformer layer is sharded across all four Pis:
  - **Column-parallel:** `q_proj`, `k_proj`, `v_proj` (partitioned cleanly by attention/KV heads: 7B `7 Q / 1 KV` heads per Pi; 14B `10 Q / 2 KV` heads per Pi), `gate_proj`, `up_proj`, and `lm_head` (vocab sharded `38,016` rows/Pi).
  - **Row-parallel:** `o_proj` and `down_proj`, each followed by an FP32 2-step butterfly all-reduce over 2.5 GbE (`0.86–1.28 ms/layer`).
  - **Effect:** Multiplies aggregate weight-streaming DRAM bandwidth to `31–34 GB/s` across four Pis (`~2.8–3.0×` single-request speedup over 1 Pi) while splitting 14B weights (`9.6 GiB` INT4) to `2.1–3.5 GiB` per Pi.
- **Continuous batching:** `int4_matmul_reuse` tiles batches up to `8` tokens in Cortex-A76 L1D, reusing each INT4 weight block across concurrent requests while keeping all 4 TP ranks lockstep-synchronized.
- **Long-context FP16 KV-cache (`FlexKVCache`):** Stores sharded K/V in `__fp16` with NEON FP16→FP32 fused dot/axpy GQA attention (`4.1–6.7×` faster than scalar FP32 attention, halving KV RAM to `56 MiB/slot` at 4K / `112 MiB/slot` at 8K on 7B, and `192 MiB/slot` at 4K / `384 MiB/slot` at 8K on 14B).

### 2. 7B Depth-2 Pipeline + Continuous Batching — Best Multi-User 7B Throughput
- **Source:** [multiseq_pipeline_daemon_20261213.cpp](distributed/coordinator/multiseq_pipeline_daemon_20261213.cpp), [multiseq_worker_20261213.cpp](distributed/worker/multiseq_worker_20261213.cpp), [multiseq_http_server_20261213.py](server/multiseq_http_server_20261213.py).
- **How it works:** Two independent 2-stage replicas (`layers 0–13` → `layers 14–27`) with **two microbatches in flight** (overlapping stage 0 and stage 1 compute), **Shortest-Remaining-Prefill-First (SRPF)** chunked prefill (`chunk=16`) with anti-starvation, and reverse-order worker shutdown.
- **Effect:** Reaches **`9.67 tok/s` aggregate** at 8 concurrent clients (`6.19–6.35 tok/s` sustained HTTP) with `2.94 s` short-prompt TTFT under mixed load.

## Custom LittleBit INT4 Format

- Group-wise INT4 quantization (`block_size=32`, packed nibbles + FP16 scale) with `BF16` embeddings and `FP32` RMSNorm/biases.
- Sharded for TP-4 via [shard_cpu_int4_tp_20261213.py](tools/shard_cpu_int4_tp_20261213.py).
- All 579 tensors of `Qwen2.5-Coder-14B-Instruct` verified at `cos=0.9952–0.9958` vs BF16 reference ([cpu14b_export_20261213.txt](results/cpu14b_export_20261213.txt)).
