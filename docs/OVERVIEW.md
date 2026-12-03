# LittleBit.AXCL — architecture and project overview

**Status: 3 December 2026 · Current deployment M44C/M45/M48 · Experimental**

LittleBit.AXCL began as a 14B learned-weight-compression project. The currently usable result is instead a **fully NPU-resident 7B coding model with a smaller resident speculative draft**, native AXCL inference and an OpenAI-compatible API on one Raspberry Pi 5 / M5Stack AX8850. [DESIGN v0.23](DESIGN.md) preserves the complete research history. Historical results must not be read as the currently deployed architecture.

## 1. What runs today

```mermaid
flowchart TD
  U[Client: chat, coding application or agent] -->|HTTP /v1/chat/completions| P[Pi Python server]
  P -->|Prompt token IDs / output token IDs| N[Resident C++ AXCL worker]
  N --> T[Qwen2.5-Coder-7B target\n28 S4 AXModels + output head]
  N --> D[Qwen2.5-Coder-0.5B draft\n24 S4 AXModels + output head]
  T <-->|Pending-token speculative verification\ncommitted KV and temporary candidates| D
  P --> U
  U -->|Tool call| X[Client-managed external tool]
  X -->|Tool result| U
```

All 28 target transformer layers and the target output head run on the AX8850. The draft's 24 layers and head also run on the AX8850. BF16 embeddings and the API/tokenizer are host-side. Native C++ uses resident model sessions and buffers, shared per-layer mask/index inputs, device-to-device hidden-state chaining, resident KV caches, logical rollback and multi-token verification. The deployed **M31 target** uses groupwise RTN INT4 converted into legacy GPTQ form and compiled with Pulsar2 7.0-patch1; this is **not calibrated GPTQ** and broad model-quality equivalence is not proven. The original draft uses separately compiled S4 artifacts; an M45 RTN-INT4 draft is an optional tested variant, not proven materially faster.

### Measured throughput: do not mix workloads

| Configuration / observation | Tokens/s | Evidence boundary |
|---|---:|---|
| Original 7B S4 conventional runtime | 3.728 | 80 warm decode tokens |
| M31 7B full NPU smoke | 4.270 | 17-token example, different quantization/build |
| M44C native 7B+0.5B speculative | **7.774** | Three prompts, 177 total tokens, exact token-ID match to M31 |
| M44C interactive prompt | 8.024 | One 256-token run |
| M45 optional draft, 1,007-token API response | 6.073 | One long request, 7.285 s native prefill |
| M48C structured tool call | 9.525 | 24 tokens, 100% accepted draft proposals in this one call |
| M48D final answer after live tool result | 8.006 | 38 tokens, 75% proposal acceptance |

Original conventional 7B vs M44C's three-prompt average is **2.09×** on the same single accelerator, but compiled weights, timing conditions and workloads differ. The exact-generation regression is **M44C against M31**, not against the older Pulsar2 4.2 conventional build. Results above are not estimates of guaranteed service throughput. One observed M44C load occupied **4,892 MiB of the 7,040 MiB accelerator CMM**, with cleanup returning to 18 MiB in that session. This is measured occupancy, not a guaranteed peak or an 8K-context budget.

## 2. Why it is faster

The original 7B decoder spent most time inside NPU layers, so Python-only tuning could not double speed. Research milestones established, separately, correct multi-token prefix verification, persistent verification buffers, direct device hidden-state chaining, logical draft rollback and delayed last-draft-token execution. A carefully tested native implementation combined these methods. In the isolated 0.5B M44B benchmark, sharing mask/index and chaining hidden state improved native draft decoding from **22.43 to 30.06 tokens/s** on the tested positions with bytewise-identical output. This isolated measurement is **not** full-service throughput.

```mermaid
flowchart LR
  A[0.5B proposes up to 3 tokens] --> B[7B checks pending token + proposals\nin one 4-position NPU pass]
  B --> C{Accepted prefix?}
  C -->|Accept| D[Commit target KV slots]
  C -->|Reject| E[Keep accepted prefix and correction]
  D --> F[Emit target-greedy identical IDs]
  E --> F
  F --> A
```

The implementation currently stops speculative verification after a **512-position prefix** and falls back to sequential target decoding; the overall target prompt-plus-output budget is **2,047 tokens**. This explains why long-response throughput may be lower than short-reference results. Draft acceptance varies by prompt; no universal acceptance rate is claimed.

## 3. API and real tool-use demonstration

The HTTP server exposes `GET /v1/models`, `GET /health`, and `POST /v1/chat/completions`, with ordinary responses, SSE streaming, measured native prefill/decode timing and an optional M45 draft flag. M48 added basic OpenAI-style `tools`, `tool_choice`, assistant `tool_calls` and `tool` result messages. One client-driven loop completed successfully on 3 December 2026:

1. User asks for Paris weather; 7B returns `get_weather({"city":"Paris"})` as a structured function call.
2. A MacBook client, **not the Pi API**, fetches live data from Open-Meteo: 8.7°C, 83% relative humidity, 4.2 km/h wind at the timestamp in the test.
3. The client submits the result as a tool message; 7B answers with the three supplied measurements.

This proves **one complete tool round trip**, not general autonomous execution. Current function-calling limitations include a single generated call per response, simple argument checks rather than full JSON Schema, buffered generation before tool-stream output, and no server-side tool execution. Greedy only, no multimodal inputs and no broad agent-library certification. API access must be protected; HTTP on a LAN is unencrypted.

## 4. Hardware and software boundaries

```mermaid
flowchart LR
  O[OMEN: checkpoint preparation\nPulsar2 4.2 / 7.0 builds] -->|Compiled AXModel + embeddings + tokenizer| P[Raspberry Pi 5, 8GB]
  P --> N[One AX8850 / AX650N\n7040 MiB CMM]
  P --> H[Host CPU / RAM / NVMe]
```

Use system `/usr/bin/python3` on the tested Pi because the local virtual environment may not expose `axengine`. For repository imports set `PYTHONPATH` to the repository root. Native M44C specifically uses compiled `native.cpp` with the AXCL runtime library. Don't start a second worker while one holds NPU sessions. Do not change driver or firmware without a separate compatibility case. See [Raspberry Pi deployment](RPI_DEPLOYMENT.md), [Getting started](../GETTING_STARTED.md) and the [M44C runtime guide](../benchmarks/m44c/README.md).

## 5. Research history, not today's deployment

**14B conventional hybrid:** 42 AX8850 layers, 6 CPU INT4 layers plus CPU head, persistent KV; historical warm decode around **1.795 tokens/s** in a 30-minute experiment. The entire 48-layer 14B model did **not** fit resident in the original compiled configuration. Initial paging experiments were much slower. These results remain in [the dated report](RESULTS_HYBRID_CPU_20261201.md).

**Learned LittleBit MLP compression:** packed binary gate/up factors and INT4 compensated down reduced one calculated MLP payload from roughly 405 MiB BF16 to 54.936 MiB. Isolated physical kernels and limited software/model-quality tests were performed; a reliable, accurate all-48-layer integrated compressed 14B model was **not** demonstrated. Training/compression was paused after later-layer quality and integration limits; see [DESIGN](DESIGN.md). The learned LittleBit factors are **not used in the deployed M44C 7B target**.

**Larger models:** Qwen3.5-9B header-only GPTQ inventory was inspected in M47, with a potential ~3.44 GiB of transformer tensor storage and substantial unquantized host embedding/head and optional vision/MTP sections. This is a feasibility study, **not a compiled, resident or validated inference system**. The previously compiled 14B remains insufficiently resident. Compilations and any material configuration changes require explicit approval.

## 6. What remains unproven

- Sustained 8–10 decode tokens/s at 8K context, and correct operation beyond the tested short/speculative boundaries.
- Broad independent coding quality and cross-quantization equivalence to original BF16 or official GPTQ models.
- Robust concurrent users, interruption/restart, production authentication, encrypted transport and unrestricted agent-framework compatibility.
- Full native compilers/residency for 9B or 14B candidates, and accurate 8K-context memory/performance budgets.

Start with [README](../README.md), [Reproducibility](../REPRODUCIBILITY.md), [Results](RESULTS_SUMMARY.md) and the complete [DESIGN v0.23](DESIGN.md). All third-party assets retain upstream licenses; no weights or vendor binaries are distributed.
