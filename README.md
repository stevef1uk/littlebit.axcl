# LittleBit.AXCL

**Native, speculative LLM inference for two deployable coding models — `Qwen2.5-Coder-7B-Instruct` and `Qwen2.5-Coder-14B-Instruct` — on a Raspberry Pi 5 (8 GB) with a single AX8850 accelerator.** Both deployments expose an OpenAI-compatible HTTP chat-completions API (`/v1/chat/completions`, SSE streaming, and client-side tool calling).

This is experimental research software, not a released model package or production-ready agent service. Both working services use conventional INT4/S4 quantization (not native binary arithmetic or a full sub-bit model); the earlier LittleBit learned-MLP compression research is preserved separately in [Design v0.26](docs/DESIGN.md).

## Two Deployable Models on One Pi 5 + AX8850

Run **one** model at a time on the AX8850 (`7,040 MiB` usable device CMM; shut down cleanly back to `18 MiB` idle CMM before switching):

| Deployment | Placement on Pi 5 + AX8850 | Context Window | AX8850 CMM | Speculative Draft | Measured Decode / Prefill | Guide |
|---|---|---:|---:|---|---|---|
| **7B (`M44C / M45 / M48`)** | 28 NPU layers + NPU head (100% NPU-resident) | `2,047` tokens (`~512` fast spec prefix) | `4,892 MiB` | `0.5B` (24 NPU layers + head) | **`7.774 tok/s`** 3-prompt ref (`8.024 tok/s` 256-tok; `6.073 tok/s` 1,007-tok) / `~5 tok/s` prefill | [7B guide](benchmarks/m44c/README.md) |
| **14B (`M62`)** | `38` KV-aliased S4 NPU layers + `10` NEON INT4 CPU tail layers + early-stop CPU INT4 head | **`4,095` tokens (4K)** full window | `6,718 MiB` | `0.5B` INT4 on **Pi 5 CPU** (`35.154 tok/s`, **`0 MiB`** CMM) | **`5.388 tok/s`** 5-prompt suite (`4.739` at 512 ctx; `4.350` at 1,500 ctx) / **`5.64–7.66 tok/s`** prefill | [14B 4K guide](benchmarks/m62/README.md) |

## Measured progress on one Raspberry Pi 5 / AX8850

| Milestone | Decode throughput | Scope & what was actually measured |
|---|---:|---|
| Conventional 7B S4 baseline | `3.728 tokens/s` | Warm 80-token decode profile, Pulsar2 4.2 |
| M31 full 7B RTN-INT4 | `4.270 tokens/s` | Single 17-token coding smoke test |
| **M44C native 7B + NPU 0.5B (`m4`)** | **`7.774 tokens/s`** | 177 generated tokens across 3 reference prompts; exact token IDs vs M31 (`2.09×` cross-run vs `3.728`) |
| M44C 7B interactive coding prompt | `8.024 tokens/s` | One 256-token generation; different workload |
| M45 7B draft variant, long API call | `6.073 tokens/s` | One 1,007-token response; slower beyond the 512-position speculative prefix |
| M48C–D 7B live Open-Meteo tool call | `9.525 / 8.006 tokens/s` | 24-token call + 38-token grounded weather reply |
| Historical 14B 1K Python hybrid (`42+6`) | `1.795–1.838 tokens/s` | Persistent KV sequential 1K baseline (`1.946 tok/s` in native C++ M60) |
| **M62 native 14B 4K (`38+10` + CPU 0.5B `m6`)** | **`5.388 tokens/s`** | **363 visible tokens across 5 coding prompts (`86.667%` accept, `5.642 tok/s` prefill, `2.77×` vs M60 sequential 1K)** |
| M62 14B long-context 4K probes | `4.739 / 4.350 tokens/s` | `512`-token prompt (`7.413 tok/s` prefill) and `1,500`-token prompt (`5.938 tok/s` prefill) |
| **M62 14B live 2-turn `get_weather` call** | **`6.343 / 4.505 tokens/s`** | 24-token structured call (`5.388 tok/s` prefill, `100%` accept) + 16-token grounded answer (`7.661 tok/s` prefill) |

**Workload caveats:** Short prompts can run faster than multi-turn or long-context prompts; sustained `8 tok/s` across arbitrary workloads or 8K context is **not** claimed. Prompt processing runs `~5 tok/s` on 7B (`p4`) and `5.6–7.7 tok/s` on 14B (`m6` chunked prefill). See [Results summary](docs/RESULTS_SUMMARY.md) and [Design v0.26](docs/DESIGN.md).

## Architectures

```mermaid
flowchart LR
    C["Client / coding agent"] <-->|"OpenAI HTTP + SSE + tool_calls"| S["Pi Python API"]
    S <--> R["Resident C++ AXCL worker"]
    R --> T7["7B M44C: 28 NPU layers + head + 24-layer 0.5B NPU draft (4,892 MiB CMM, 2K ctx)"]
    R --> T14["14B M62: 38 KV-aliased NPU layers (6,718 MiB CMM, 4K ctx) + 10 NEON CPU INT4 layers + CPU 0.5B draft"]
    C -->|"Executes chosen tool"| E["External API / client tool"]
    E -->|"role: tool result"| C
```

Both API servers use a single resident worker (`threading.Lock`), greedy verification, and client-side tool execution: external tools run in the **client application**, not on the Pi server or AX8850.

## Start here

- [Project overview](docs/OVERVIEW.md): side-by-side 7B & 14B architecture, speculative mechanics, and research boundary.
- [Getting started](GETTING_STARTED.md): choose 7B (`:8000`) or 14B 4K (`:8080`), install Pi artifacts, benchmark, and launch.
- [7B native runtime guide](benchmarks/m44c/README.md): M44C/M45/M48 API, tool calling, and limits.
- [14B 4K native runtime guide](benchmarks/m62/README.md): M62 API, `curl` examples, tool calling, and limits.
- [Raspberry Pi deployment](docs/RPI_DEPLOYMENT.md) & [Reproducibility](REPRODUCIBILITY.md): provenance, OMEN build recipes, checksums, and verification gates.
- [Results summary](docs/RESULTS_SUMMARY.md), [roadmap](docs/ROADMAP.md), and [Design v0.26](docs/DESIGN.md).

No Qwen weights, compiled AXModels, vendor drivers, SDKs, API keys, or binaries are shipped with this repository. Hardware deployment requires your own licensed vendor toolchain and verified source checkpoints.

## Hardware and research status

- **Pi:** Raspberry Pi 5 (8 GB), one M5Stack LLM-8850AI / AX8850 (`7,040 MiB` CMM), Debian 13 ARM64, AXCL driver/firmware `3.6.4` and `axclhost` `3.6.5`.
- **OMEN build workstation:** 32 GB RAM, RTX 4070 SUPER (12 GB VRAM), Pulsar2 `4.2` and `7.0-patch1-lite` (`littlebit-pulsar2-v7`).
- **Active focus:** preserving both 7B (2K) and 14B (4K) services, extending context toward 8K, broader held-out coding evaluation, and keeping historical LittleBit V1/V2 binary-factor studies accurately documented.

Source is experimental and not peer reviewed. Third-party model, compiler, and upstream LittleBit licenses apply; do not redistribute their artifacts without verifying permissions. See [Licensing](docs/LICENSES.md).
