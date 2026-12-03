# LittleBit.AXCL

**Native, speculative LLM inference on a single AX8850 accelerator attached to a Raspberry Pi 5.** The current demonstrated deployment is **Qwen2.5-Coder-7B-Instruct** (28 NPU transformer layers and NPU output head), accelerated by a resident **Qwen2.5-Coder-0.5B-Instruct** draft (24 NPU layers and NPU output head). It exposes an OpenAI-compatible chat-completions API, including basic function/tool calling.

This is experimental research, not a released model package or production-ready agent service. The original 14B learned-MLP compression work is preserved as research history; it is **not** what powers the current 7B service.

## Measured progress on one Raspberry Pi / AX8850

| Milestone | Decode throughput | What was actually measured |
|---|---:|---|
| Original conventional 7B S4 runtime | **3.728 tokens/s** | Warm 80-token decode profile, Pulsar2 4.2 |
| M31 full 7B RTN-INT4 runtime | **4.270 tokens/s** | Single 17-token coding smoke test, different compiled weights |
| M44C native speculative service | **7.774 tokens/s** | 177 generated tokens across three reference prompts; exact token IDs vs M31 |
| M44C interactive coding prompt | **8.024 tokens/s** | One 256-token generation; different workload |
| M45 draft variant, long API example | **6.073 tokens/s** | One 1,007-token response; slower after the speculative prefix is exhausted |
| M48C tool-call generation | **9.525 tokens/s** | 24-token structured function call; short request only |

**The 7.774 vs 3.728 numbers represent a 2.09× cross-run gain**, not a controlled, same-weights benchmark. Short samples can exceed 8 tokens/s; sustained 8 tokens/s at long context has **not** been established. Prompt processing typically runs around 5 tokens/s in the observed API examples, and context remains capped at 2,047 tokens total. For details and limitations see [Results](docs/RESULTS_SUMMARY.md) and [Design v0.23](docs/DESIGN.md).

## Architecture

```mermaid
flowchart LR
    C[Client / coding agent] <-->|Chat completions + tool calls| S[Pi Python API]
    S <--> R[Native C++ AXCL worker]
    R --> T[7B target: 28 AX8850 layers + head]
    R --> D[0.5B draft: 24 AX8850 layers + head]
    T <-->|Multi-token verification, persistent KV| D
    C -->|Executes chosen tool| E[External API / application]
    E -->|Tool result message| C
```

The API uses a single resident worker, greedy decoding and speculative verification. External tools execute in the **client application**, not in the NPU or the HTTP server. M48A–D verified tool selection, structured `tool_calls`, a real Open-Meteo request on the client and a grounded final answer.

## Start here

- [Project overview](docs/OVERVIEW.md): current deployment, technical architecture and historical separation.
- [Getting started](GETTING_STARTED.md): prerequisite model artifacts, Pi compilation and API startup.
- [Native runtime guide](benchmarks/m44c/README.md): exact runtime expectations, optional M45 draft, tool API and limitations.
- [Reproducibility](REPRODUCIBILITY.md): checkpoint provenance, build recipe, reference tests and remaining gaps.
- [Results summary](docs/RESULTS_SUMMARY.md) and [roadmap](docs/ROADMAP.md).
- [Design v0.23](docs/DESIGN.md): full research record including negative results and M45–M48 evidence.

No Qwen checkpoint, compiled AXModel, driver, SDK, API key or binary is shipped with this repository. Hardware deployment depends on your own licensed vendor toolchain and verified source models. Do not treat the commands as a validated clean-room installer.

## Hardware and research status

- **Pi:** Raspberry Pi 5 (8 GB), one M5Stack LLM-8850AI / AX8850, Debian 13 ARM64, AXCL driver/firmware 3.6.4 and axclhost 3.6.5 at the tested point.
- **OMEN:** RTX 4070 SUPER (12 GB), Pulsar2 4.2 and 7.0-patch1-lite for specific, separately compiled experiments.
- **Current investigation:** feasibility of larger resident models, including Qwen3.5-9B. Tensor-header inventory is not evidence that such a model compiles, fits or runs accurately. The historical 14B split CPU/NPU runtime remains a slower research artifact.

Source is experimental and not peer reviewed. Third-party model, compiler and upstream LittleBit licenses apply; do not redistribute their artifacts without verifying permissions. See [Licensing](docs/LICENSES.md).
