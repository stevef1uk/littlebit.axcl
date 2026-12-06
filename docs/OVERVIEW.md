# LittleBit.AXCL — architecture and project overview

**Status: 6 December 2026 · Current deployments: 7B (`M44C/M45/M48`) and 14B 4K (`M62`) · Experimental**

LittleBit.AXCL began as a 14B learned-weight-compression project and now delivers **two deployable OpenAI-compatible coding LLM services** on one Raspberry Pi 5 (8 GB) + single M5Stack AX8850 (`7,040 MiB` CMM):

1. **`Qwen2.5-Coder-7B-Instruct` (`M44C / M45 / M48`, 2K context):** fully NPU-resident (`28` target layers + head + `24`-layer `0.5B` draft in `4,892 MiB` CMM), prioritizing maximum decode speed (`~7.8 tok/s`).
2. **`Qwen2.5-Coder-14B-Instruct` (`M62`, 4K context):** hybrid **`38` KV-aliased NPU layers + `10` NEON CPU INT4 layers + early-stopping CPU head + `0 MiB`-CMM CPU `0.5B` INT4 draft** (`6,718 MiB` CMM), prioritizing 14B coding quality and full `4,095`-token context at `5.388 tok/s`.

Both deployments use conventional INT4/S4 quantization; [DESIGN v0.26](DESIGN.md) preserves the complete historical LittleBit binary-compression and M50–M62 engineering record.

## 1. What runs today — two deployable models

```mermaid
flowchart TD
  U["Client: chat, coding app, or agent"] -->|"HTTP /v1/chat/completions"| P["Pi Python HTTP server + tokenizer"]
  P -->|"Prompt IDs / streamed or tool JSON"| N["Resident C++ AXCL worker"]
  N --> M7["Option A - 7B (M44C): 28 NPU layers + head + 24-layer 0.5B NPU draft"]
  N --> M14["Option B - 14B 4K (M62): 38 KV-aliased NPU layers + 10 NEON CPU INT4 layers + CPU 0.5B INT4 draft"]
  P --> U
  U -->|"Tool call"| X["Client-managed external tool"]
  X -->|"role: tool result"| U
```

| Aspect | Option A: `7B` (`M44C / M45 / M48`) | Option B: `14B 4K` (`M62`) |
|---|---|---|
| Target placement | All `28` S4 layers + S8 head on AX8850 | `38` S4 layers (`0..37`) on AX8850; `10` INT4 layers (`38..47`) + early-stop INT4 head on Pi 5 CPU (`NEON + OpenMP`) |
| `0.5B` draft placement | `24` S4 layers + head on AX8850 (`30.06 tok/s` isolated) | All `24` INT4 layers + head on **Pi 5 CPU** (`35.154 tok/s`, **`0 MiB` CMM**, `352 MiB` RSS) |
| AX8850 CMM used / idle | `4,892 / 7,040 MiB` (`18 MiB` idle cleanup) | **`6,718 / 7,040 MiB`** via native KV prefix-aliasing (`18 MiB` idle cleanup) |
| Speculative config | `m4` (`k = 3` proposals/cycle), prefix cap `~512` | **`m6` (`k = 5` proposals/cycle)** across `[512, 2048, 3968]` shape groups |
| Max context | `2,047` tokens total | **`4,095` tokens (4K)** total |
| Quantization format | M31 groupwise RTN INT4 (legacy GPTQ layout) + Pulsar2 S4; S4/RTN draft | Pulsar2 S4 on NPU (`38` layers); block-32 asymmetric-signed INT4 on CPU tail/head/draft |

### Measured throughput (do not mix workloads)

| Deployment / workload | Decode (`tok/s`) | Prefill (`tok/s`) | Evidence boundary |
|---|---:|---:|---|
| `7B` S4 conventional runtime (historical baseline) | `3.728` | — | `80` warm decode tokens (Pulsar2 4.2) |
| **`7B` M44C native (`+` original 0.5B NPU draft)** | **`7.774`** | — | `3` prompts, `177` tokens, exact match to M31 (`2.09×` cross-run vs `3.728`) |
| `7B` M44C interactive coding prompt | `8.024` | — | Single `256`-token generation |
| `7B` M45 draft, long API request | `6.073` | `~4.8–5` | Single `1,007`-token reply (crosses `512` speculative cap) |
| `7B` M48C–D live Open-Meteo tool round trip | `9.525 / 8.006` | `~5` | `24`-tok call + `38`-tok grounded answer |
| `14B` 1K sequential hybrid (`42+6`, C++ M60) | `1.946` | — | `32` warm tokens (`1.795–1.838 tok/s` earlier Python baseline) |
| **`14B` M62 (`4K m6`, `38+10` + CPU 0.5B)** | **`5.388`** | **`5.642`** | **`5` coding prompts (`363` vis tok, `86.7%` accept, `5.261 tok/cyc`, `362/363` match vs `42+6` ref, `2.77×` vs M60)** |
| `14B` M62 long-context 4K probes | `4.739 / 4.350` | `7.413 / 5.938` | `512`-tok and `1,500`-tok prompts (`96` gen tok each, `100%` accept) |
| **`14B` M62 live 2-turn `get_weather` tool trip** | **`6.343 / 4.505`** | **`5.388 / 7.661`** | Turn 1 (`119→24` tok, `100%` accept) + Turn 2 (`183→16` tok, grounded reply) |

Run **only one** model server at a time on the Pi (`POST /shutdown` or clean exit returns AX8850 CMM to `18 MiB`).

## 2. Why both deployments are fast

```mermaid
flowchart LR
  A["0.5B draft proposes k tokens (k=3 on 7B NPU; k=5 on 14B Pi 5 CPU)"] --> B["Target verifies pending + k tokens in 1 batched NPU+CPU pass"]
  B --> C{"Accepted prefix?"}
  C -->|"Commit prefix + bonus token"| D["Zero-copy aliased / D2D KV commit"]
  C -->|"Rollback draft on mismatch"| D
  D --> A
```

- **Common fast path:** Persistent device buffers, shared per-layer masks/indices, device-to-device hidden chaining (`10.35 ms/cycle` total D2D KV commit on 14B M62), delayed last-draft-token rollback, and greedy target-identical verification.
- **M62 14B breakthroughs (why 4K fits at 5.4 tok/s):**
  1. **Native C++ KV prefix-aliasing (`benchmarks/m61/test_kv_alias.cpp`):** Verification shape groups (`cap=512, 2048, 3968`) bind directly to `group 0`'s caller-owned device `K_cache` / `V_cache`, cutting 4K NPU footprint from `202` to **`176.5 MiB/layer`** (`38` NPU layers fit inside `6,718 / 7,040 MiB` CMM instead of `33`) with zero bit differences.
  2. **Zero-CMM CPU 0.5B draft:** Exporting `0.5B` to block-32 INT4 on Cortex-A76 runs at **`35.154 tok/s`** (`28.45 ms/tok`) at `threads=2` while freeing `~400–512 MiB` of AX8850 CMM for 14B layers.
  3. **Batched `NEON + OpenMP` CPU tail & early-stopping LM head:** Vectorizing GQA across `(batch=6 × 8 KV heads)` keeps 10-layer batch-6 tail execution at `276–288 ms` (`346.1 ms` cycle avg across lengths), while splitting the `152K` vocab head into `b4+b2` skips unnecessary rows on early mismatch (`5.623` avg rows, `104.5 ms/cycle`).

## 3. API and live tool-calling demonstrations

Both servers expose `GET /v1/models`, `GET /health`, and `POST /v1/chat/completions` (JSON + SSE streaming + OpenAI-subset `tools`, `tool_choice`, `tool_calls`, and `role: "tool"`). The 14B server also exposes `POST /shutdown` for clean `18 MiB` CMM teardown.

- **7B (`M48D`, 3 Dec 2026):** `get_weather("Paris")` → MacBook client fetched live Open-Meteo (`8.7°C`, `83%` humidity, `4.2 km/h`) → 7B returned grounded answer (`9.525 / 8.006 tok/s`).
- **14B 4K (`M62`, 5 Dec 2026):** `get_weather("Paris")` (`51` lines schema, `119` tokens) → 14B emitted `{"name":"get_weather","arguments":{"city":"Paris"}}` (`6.343 tok/s`, `100%` accept) → client returned `14°C`, `partly cloudy` → 14B returned `"The weather in Paris is partly cloudy with a temperature of 14°C."` (`7.661 tok/s` prefill, `4.505 tok/s` decode).

**Shared API limits:** single-request lock (serialized inference), one tool call per assistant turn, simple `required`/`additionalProperties` argument checks (not full JSON Schema), buffered streaming when tools are enabled, greedy decoding, and **no server-side tool execution**.

## 4. Hardware and software boundaries

```mermaid
flowchart LR
  O["OMEN workstation: checkpoint prep + Pulsar2 4.2 / 7.0-patch1-lite"] -->|"Compiled AXModel + BF16 embed + INT4 exports"| P["Raspberry Pi 5, 8 GB RAM"]
  P --> N["One AX8850 / AX650N (7,040 MiB CMM)"]
  P --> H["4x Cortex-A76 CPU + NVMe"]
```

- Always use system `/usr/bin/python3` on the Pi (`transformers` for 7B; `tokenizers` stdlib-fast loader for 14B). Do not modify the Pi's Python environment or run two AX8850 workers concurrently.
- See [Getting started](../GETTING_STARTED.md), [Raspberry Pi deployment](RPI_DEPLOYMENT.md), [7B runtime guide](../benchmarks/m44c/README.md), and [14B 4K runtime guide](../benchmarks/m62/README.md).

## 5. Historical research background

- **Earlier 14B baselines:** initial paging (`0.0310 tok/s`, 35 resident + 13 paged) and unbatched 1K hybrid (`42+6` Python `1.795–1.838 tok/s` in [RESULTS_HYBRID_CPU_20261201.md](RESULTS_HYBRID_CPU_20261201.md)) were stepping stones to M60–M62's `5.388 tok/s` 4K runtime.
- **LittleBit V1 / V2 compression studies:** packed binary gate/up factors (`~54.9 MiB/layer`) and M50–M55 pruning/Kronecker/butterfly experiments did not match dense S4/INT4 quality-per-CMM at full 48-layer scale. LittleBit compression is preserved as research history and is **not** used in the deployed M44C 7B or M62 14B services.

## 6. What remains unproven

- Sustained `8–10 tok/s` at `8K` context (`8,191` tokens).
- Broad held-out coding quality benchmarks (e.g., full HumanEval / LiveCodeBench comparing BF16 vs M31 RTN 7B vs M62 38+10 INT4/S4 14B).
- Multi-user concurrency, TLS/gateway hardening, automatic crash recovery, and full agent-framework compatibility.

Start with [README](../README.md), [Getting started](../GETTING_STARTED.md), [Reproducibility](../REPRODUCIBILITY.md), [Results summary](RESULTS_SUMMARY.md), and [DESIGN v0.26](DESIGN.md). Third-party assets retain upstream licenses ([Licensing](LICENSES.md)); no weights or vendor binaries are distributed.
