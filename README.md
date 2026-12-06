# LittleBit.AXCL

**Run two quantized coding LLMs — `Qwen2.5-Coder-7B-Instruct` and `Qwen2.5-Coder-14B-Instruct` — natively on a Raspberry Pi 5 (8 GB) with a single AX8850 M.2 AI accelerator.**

Both deployments use speculative decoding with a `0.5B` draft model and expose an OpenAI-compatible HTTP API (`/v1/chat/completions`, SSE streaming, and client-side function/tool calling).

This is an experimental research repository, not a turnkey product or model-weight distribution. Both working runtimes use conventional INT4 quantization (no native binary arithmetic or full sub-bit model is claimed); the earlier binary-factor compression research is preserved separately in [Design v0.26](docs/DESIGN.md).

## Choose between two deployable models

Run **one** model at a time on the AX8850 (`7,040 MiB` usable accelerator memory; shut down cleanly back to `18 MiB` idle before switching):

| Model | Context Window | How it runs | Accelerator Memory | HumanEval-50 (`pass@1`) | Measured Decode / Prefill | Pre-built Weights & Guide |
|---|---:|---|---:|---:|---|---|
| **`Qwen2.5-Coder-7B-Instruct`** *(fastest decode & higher pass@1)* | `2,047` tokens | 100% NPU-resident (`28` layers + head) with NPU `0.5B` draft | `4,892 MiB` | **`43 / 50 (86.0%)`** *(vs `88.4%` BF16 ref)* | **`8.53 tok/s`** HumanEval-50 (`7.77–8.02` ref; `6.07` at 1K) / `5.22 tok/s` prefill | [HF 7B weights](https://huggingface.co/Seahop/Qwen2.5-Coder-7B-Instruct-AX8850) · [7B guide](benchmarks/m44c/README.md) |
| **`Qwen2.5-Coder-14B-Instruct`** *(4K context & faster prefill)* | **`4,095` tokens (4K)** | Hybrid: `38` NPU layers + `10` NEON CPU layers + Pi 5 CPU `0.5B` draft (`0 MiB` NPU) | `6,718 MiB` | **`40 / 50 (80.0%)`** *(`41/50` non-truncated vs `89.6%` BF16 ref)* | **`5.62 tok/s`** HumanEval-50 (`5.39` coding suite; `4.74` @ 512 / `4.35` @ 1,500) / **`7.65 tok/s`** prefill | [HF 14B weights](https://huggingface.co/Seahop/Qwen2.5-Coder-14B-Instruct-AX8850-4K) · [14B guide](benchmarks/m62/README.md) |

> **Matched HumanEval-50 (`seed=2029`, direct Pi 5 USB-C power):** Both models ran the identical 50-problem coding subset cleanly (`38` passed by both, `2` solved only by 14B, `5` solved only by 7B; 14B also truncated `1` verbose response at the `384`-token cap). Throughput depends on prompt length and draft acceptance rate; sustained `8+ tok/s` at long context or 8K is not claimed. For per-task data and milestone history, see [HumanEval-50 report](benchmarks/m62/HUMANEVAL50_REPORT.md), [Results summary](docs/RESULTS_SUMMARY.md), and [Design v0.26](docs/DESIGN.md).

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
- [Matched HumanEval-50 benchmark](benchmarks/m62/HUMANEVAL50_REPORT.md), [Results summary](docs/RESULTS_SUMMARY.md), [Roadmap](docs/ROADMAP.md), and [Design v0.26](docs/DESIGN.md): head-to-head 7B vs 14B evaluation and full experimental history.

No model weights, compiled `.axmodel` graphs, vendor SDKs, drivers, API keys, or binaries are shipped inside this Git repository. Compiled AXModel & INT4 packages (`Apache-2.0`, derived from Qwen2.5-Coder, no SDK binaries included, **requires an AX8850 / AX650N accelerator**) are hosted separately on Hugging Face: [`Seahop/Qwen2.5-Coder-7B-Instruct-AX8850`](https://huggingface.co/Seahop/Qwen2.5-Coder-7B-Instruct-AX8850) and [`Seahop/Qwen2.5-Coder-14B-Instruct-AX8850-4K`](https://huggingface.co/Seahop/Qwen2.5-Coder-14B-Instruct-AX8850-4K).

## Hardware notes

- **Target board:** Raspberry Pi 5 (8 GB RAM, Debian 13 ARM64) + one M5Stack LLM-8850AI / AX8850 M.2 card (`7,040 MiB` CMM, AXCL `3.6.4`).
- **Build workstation:** x86-64 Linux PC (32 GB RAM, RTX 4070 SUPER) running Axera's Pulsar2 toolchain (`4.2` / `7.0-patch1-lite`) to compile models deployed to the Pi.

Source code is experimental and not peer reviewed. Third-party model, compiler, and upstream LittleBit licenses apply; do not redistribute third-party artifacts without checking permissions. See [Licensing](docs/LICENSES.md).
