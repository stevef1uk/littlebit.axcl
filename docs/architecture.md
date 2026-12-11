# Architecture — current system and distributed-ARM target

**Status:** Phase 0 (audit). This document describes the system as built and the target
architecture for the distributed ARM CPU cluster. It does **not** authorise source
restructuring; see `phase1-plan.md` and the Phase 0 gate.

**Branch:** `distributed_cpu` (based on `main`).

**Licensing:** independently authored code is Apache-2.0. Upstream Samsung LittleBit is
CC BY-NC 4.0; Qwen weights are Apache-2.0 with unresolved redistribution terms. No model
weights or vendor SDK binaries are committed or published.

---

## 1. Scope

The project currently deploys two single-node OpenAI-compatible coding services on a
Raspberry Pi 5 + one AX8850 (AX650N) accelerator. The distributed work adds a
**hardware-independent ARM CPU inference backend** and a **multi-node layer-pipeline**, so
models that cannot fit one 8 GB Pi can be split across several Pis over ordinary Ethernet.

Two objectives, explicitly separated:

1. **Distributed model capacity** — weights sharded across nodes.
2. **Aggregate throughput** — improve as nodes and concurrent requests are added.

No claim is made that adding nodes improves single-request decode latency.

---

## 2. Current system (as built)

### 2.1 Deployments

| Deployment | Model | Placement | Context | Evidence |
|---|---|---|---|---|
| `M44C/M45/M48` | `Qwen2.5-Coder-7B-Instruct` | all `28` S4 layers + head on AX8850 | 2K | `benchmarks/m44c/` |
| `M62` | `Qwen2.5-Coder-14B-Instruct` | `38` KV-aliased S4 layers on AX8850 + `10` NEON INT4 CPU tail layers (`38..47`) + CPU head + CPU `0.5B` draft | 4K | `benchmarks/m62/` |

All throughput figures are **measured** on Pi 5 + AX8850 and recorded in
`benchmarks/m62/M62_REPORT.md`, `docs/OVERVIEW.md`, and `docs/RESULTS_SUMMARY.md`. They are
not projections for the CPU cluster.

### 2.2 Runtime data flow (M62, 14B 4K)

```mermaid
flowchart TD
  C["Client"] -->|"HTTP /v1/chat/completions"| S["m62_server.py (stdlib + tokenizers)"]
  S -->|"GEN <max> <ids...> / QUIT"| W["m62_worker (C++)"]
  W --> E["Embeddings (BF16, mmap)"]
  E --> N["38 NPU layers (axclrt, aliased KV)"]
  N --> T["10 CPU INT4 tail layers (NEON + OpenMP)"]
  T --> H["Early-stop INT4 LM head (b4+b2)"]
  H --> D["0.5B CPU INT4 draft (NEON + OpenMP)"]
  D --> W2["Speculative verify loop"]
  W2 -->|"CHUNK ids / DONE stats"| S
  S -->|"SSE / JSON"| C
```

Key properties of the current implementation:

- **Single C++ translation unit** `benchmarks/m62/m62_worker.cpp` (~1271 lines) contains
  both NPU orchestration and all CPU code. `<axcl.h>` is included at line 2.
- **CPU work is a large fraction of the cycle:** in the M62 report, NPU + KV commit is
  `363.7 ms/cycle` (`37.3%`) while CPU tail/head/draft is `612.7 ms/cycle` (`62.7%`).
  This is why a standalone CPU backend is technically plausible even for the 14B model
  when its weights are distributed.
- **Model artifacts are gitignored** (`/models/`, `/checkpoints/`, `/compiled/`) and are
  absent from the OMEN checkout. See `model-format.md` for exact layouts and
  `phase1-plan.md` for the bootstrap step.
- **Line protocol** (`READY`, `GEN`, `CHUNK`, `DONE`, `QUIT`, `BYE`) is the stable seam
  between the Python API and any inference engine. It is backend-neutral and is retained
  for the CPU engine and the future coordinator/worker.

### 2.3 What is reusable vs accelerator-specific

| Responsibility | Current location | Reusable for CPU backend? |
|---|---|---|
| INT4 block math, NEON matmul | `m62_worker.cpp:99`, `:196` | Yes (extract; add scalar/x86) |
| RMSNorm, RoPE | `m62_worker.cpp:163`, `:243` | Yes |
| KV cache + GQA attention | `m62_worker.cpp:296`, `:544` | Yes (parameterise heads/layers) |
| Transformer layer | `m62_worker.cpp:369`, `:580` | Yes (replace constants with config) |
| Embedding + LM head + greedy | `m62_worker.cpp:407`, `:539`, `:621` | Yes |
| Weight mmap + `Block` layout | `m62_worker.cpp:105` | Yes |
| NPU engines, aliased KV, CMM | `m62_worker.cpp:667`–`:981` | No (AXCL-only) |
| HTTP API + tokenizer + tools | `m62_server.py`, `tool_protocol.py` | Yes (unchanged) |

---

## 3. Target architecture (parallel tree)

New code is added **alongside** the existing tree. `benchmarks/m62/` and
`benchmarks/m44c/` remain the frozen AXCL reference. Nothing is moved.

```text
littlebit.axcl/
├── common/                     # hardware-independent types & interfaces
│   ├── tensor/                 # TensorDesc, dtype, shape, strides
│   ├── model/                  # ModelConfig, manifest, WeightShard, shard loader
│   ├── tokenizer/              # tokenizer abstraction (Python bridge initially)
│   ├── quantization/           # INT4 Block layout, dequant/quant reference
│   ├── sampling/               # greedy now; sampling policy later
│   └── inference/              # InferenceEngine facade, request/response structs
├── backends/
│   ├── axcl/                   # thin adapter over existing M62 code (Phase 2+)
│   └── arm_cpu/
│       ├── neon_matmul.cpp     # extracted NEON path (#if __aarch64__)
│       ├── scalar_matmul.cpp   # portable reference path (x86 + aarch64)
│       ├── x86_matmul.cpp      # optional AVX2 (OMEN development only)
│       ├── quantized_matmul.cpp
│       ├── attention.cpp
│       ├── rope.cpp
│       ├── kv_cache.cpp
│       ├── transformer_layer.cpp
│       └── cpu_runtime.cpp     # CpuModel assembly + generate loop
├── distributed/
│   ├── coordinator/            # registration, placement, request scheduling
│   ├── worker/                 # shard load, layer execution, metrics
│   ├── transport/              # persistent TCP, versioned binary protocol
│   └── monitoring/
├── server/                     # OpenAI API over the line protocol (Python)
├── tests/{unit,integration,distributed,benchmarks}/
├── CMakeLists.txt              # separate cpu / axcl / test targets
└── docs/
```

### 3.1 Responsibility map (existing → target)

| Target component | Source of truth today |
|---|---|
| `common/quantization` | `m62_worker.cpp:99-241`, `export/export_cpu_*` |
| `common/model` (manifest) | currently implicit in `T_*`/`D_*` constants; to be introduced |
| `backends/arm_cpu/*` | `m62_worker.cpp:163-664` |
| `backends/axcl` (adapter) | `m62_worker.cpp:667-1128` (kept in place) |
| `server/` | `benchmarks/m62/m62_server.py`, `tool_protocol.py` |
| Distributed (Phase 2+) | new; protocol inspired by the existing line protocol |

### 3.2 Distribution model

- **Layer-based (pipeline) partitioning first.** Contiguous transformer layer ranges per
  worker. No tensor parallelism over Ethernet.
- **Coordinator** holds the API, tokenizer, placement plan and request queue; it is not in
  the per-layer activation path after dispatch.
- **Workers** own only their shard and the KV cache for their layers. KV is never
  centralised.
- **Transport** is persistent TCP with a versioned binary framing (no JSON tensors),
  length/dimension validation, and checksums. Trusted private LAN; documented as such.

```mermaid
flowchart LR
  C["Client"] --> CO["Coordinator (Pi A)"]
  CO --> W1["Worker Pi 1: embed + layers 0..k"]
  W1 --> W2["Worker Pi 2: layers k+1..m"]
  W2 --> W3["Worker Pi 3: layers m+1..n + head"]
  W3 --> CO
  CO --> C
```

---

## 4. Deployment and network assumptions

- Cluster nodes: Raspberry Pi 5, 8 GB, aarch64 Raspberry Pi OS, 2.5 GbE, no AX8850.
- Current LAN addressing observed during audit: `rpi5b = 192.168.10.2`,
  `rpi5d = 192.168.10.6` (the older `192.168.1.60` address is no longer reachable).
- `rpi5d` is reachable with key auth; `rpi5b` requires password auth and was not
  inspected. A gluster volume is mounted at `/mnt/gluster` on `rpi5d` but holds git repos
  and k8s data, not model shards.
- Ports and bind addresses are configurable; worker ports must never be exposed to the
  public internet. Authentication between coordinator and workers is required before any
  non-trusted deployment.

---

## 5. Non-goals for Phase 1

- No distributed execution, batching, pipeline scheduling, or speculative decoding in the
  CPU backend.
- No GGUF support (a separate importer may be designed later; formats are not
  interchangeable).
- No rewrite of the AXCL backend.
- No new mandatory dependency on RDMA/specialised transport.

---

## 6. Related documents

- `cpu-backend-audit.md` — function and dependency inventory.
- `model-format.md` — INT4/BF16 layouts and manifest proposal.
- `cpu-backend-interface.md` — proposed C++ interfaces.
- `phase1-plan.md` — incremental implementation and test plan.
