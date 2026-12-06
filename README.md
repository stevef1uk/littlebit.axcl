# LittleBit.AXCL

**Run two quantized coding LLMs — `Qwen2.5-Coder-7B-Instruct` and `Qwen2.5-Coder-14B-Instruct` — natively on a Raspberry Pi 5 (8 GB) with a single AX8850 M.2 AI accelerator.**

Both deployments use speculative decoding with a `0.5B` draft model and expose an OpenAI-compatible HTTP API (`/v1/chat/completions`, SSE streaming, and client-side function/tool calling).

This is an experimental research repository, not a turnkey product or model-weight distribution. Both working runtimes use conventional INT4 quantization (no native binary arithmetic or full sub-bit model is claimed); the earlier binary-factor compression research is preserved separately in [Design v0.26](docs/DESIGN.md).

## Choose between two deployable models

Run **one** model at a time on the AX8850 (`7,040 MiB` usable accelerator memory; shut down cleanly back to `18 MiB` idle before switching):

| Model | Context Window | How it runs | Accelerator Memory | Measured Decode / Prefill | Runtime Guide |
|---|---:|---|---:|---|---|
| **`Qwen2.5-Coder-7B-Instruct`** *(fastest)* | `2,047` tokens | 100% NPU-resident (`28` layers + head) with NPU `0.5B` draft | `4,892 MiB` | **`~7.8–8.0 tok/s`** short (`6.1 tok/s` at 1K tokens) / `~5 tok/s` prefill | [7B runtime guide](benchmarks/m44c/README.md) |
| **`Qwen2.5-Coder-14B-Instruct`** *(stronger coding + 4K)* | **`4,095` tokens (4K)** | Hybrid: `38` NPU layers + `10` NEON CPU layers + Pi 5 CPU `0.5B` draft (`0 MiB` NPU) | `6,718 MiB` | **`5.39 tok/s`** coding suite (`4.74` at 512 ctx; `4.35` at 1,500 ctx) / **`5.6–7.7 tok/s`** prefill | [14B 4K runtime guide](benchmarks/m62/README.md) |

> Throughput depends on prompt length and draft acceptance rate; sustained `8+ tok/s` across arbitrary long-context workloads or 8K context is not claimed. For milestone-by-milestone numbers and methodology, see [Results summary](docs/RESULTS_SUMMARY.md) and [Design v0.26](docs/DESIGN.md).

## Architecture

```mermaid
flowchart LR
    C["Client / coding agent"] <-->|"OpenAI HTTP + SSE + tool calls"| S["Pi Python API"]
    S <--> R["Resident C++ AXCL worker"]
    R --> T7["7B: all 28 layers + 0.5B draft on AX8850 (2K context)"]
    R --> T14["14B 4K: 38 layers on AX8850 + 10 layers & 0.5B draft on Pi 5 CPU"]
    C -->|"Executes chosen tool"| E["External API / client tool"]
    E -->|"Tool result message"| C
```

Both servers handle one serialized request at a time with greedy decoding. When function calling is enabled, the model emits structured `tool_calls` JSON and external tools execute in your **client application**, not on the Pi server or accelerator.

## Start here

- [Getting started](GETTING_STARTED.md): choose 7B (`:8000`) or 14B 4K (`:8080`), prepare local model directories, validate, and start the API.
- [Project overview](docs/OVERVIEW.md): how speculative decoding, KV prefix-aliasing, and the hybrid NPU/CPU split work.
- [7B runtime guide](benchmarks/m44c/README.md) & [14B 4K runtime guide](benchmarks/m62/README.md): copy-pasteable `curl` chat, streaming, and tool-calling examples.
- [Raspberry Pi deployment](docs/RPI_DEPLOYMENT.md) & [Reproducibility](REPRODUCIBILITY.md): OMEN build steps, Pi hardware setup, and verification gates.
- [Using these techniques on other platforms](docs/PORTABILITY.md): running on x86 hosts with an AX8850, tight-VRAM GPUs, or other edge NPUs (and when to use `llama.cpp` / `vLLM` instead).
- [Results summary](docs/RESULTS_SUMMARY.md), [Roadmap](docs/ROADMAP.md), and [Design v0.26](docs/DESIGN.md): full experimental history and negative results.

No model weights, compiled `.axmodel` graphs, vendor SDKs, drivers, API keys, or binaries are shipped in this repository.

## Hardware notes

- **Target board:** Raspberry Pi 5 (8 GB RAM, Debian 13 ARM64) + one M5Stack LLM-8850AI / AX8850 M.2 card (`7,040 MiB` CMM, AXCL `3.6.4`).
- **Build workstation:** x86-64 Linux PC (32 GB RAM, RTX 4070 SUPER) running Axera's Pulsar2 toolchain (`4.2` / `7.0-patch1-lite`) to compile models deployed to the Pi.

Source code is experimental and not peer reviewed. Third-party model, compiler, and upstream LittleBit licenses apply; do not redistribute third-party artifacts without checking permissions. See [Licensing](docs/LICENSES.md).
