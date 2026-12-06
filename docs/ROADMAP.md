# LittleBit.AXCL roadmap

**Updated: 6 December 2026.** Research prioritization document — **not** authorization to run expensive builds, change firmware, or overwrite validated models. Measurements and full engineering logs live in [DESIGN v0.26](DESIGN.md).

## Current working results

Two OpenAI-compatible coding models run on one Raspberry Pi 5 (8 GB) + single AX8850 (`7,040 MiB` CMM):

1. **`Qwen2.5-Coder-7B-Instruct` (`M44C / M45 / M48`, 2K context):** fully NPU-resident (`4,892 MiB` CMM), `7.774 tok/s` across 3 reference prompts (`8.024 tok/s` 256-tok interactive, `6.073 tok/s` 1,007-tok reply, `9.525 / 8.006 tok/s` live Open-Meteo tool call).
2. **`Qwen2.5-Coder-14B-Instruct` (`M62`, 4K context):** hybrid `38` KV-aliased S4 NPU layers (`6,718 MiB` CMM) + `10` NEON INT4 CPU layers + early-stopping CPU head + `0 MiB`-CMM CPU `0.5B` INT4 draft (`35.154 tok/s`), achieving **`5.388 tok/s`** decode / **`5.642 tok/s`** prefill on the 5-prompt coding suite (`86.667%` accept, `362/363` tokens matching `42+6` ref), `4.739 tok/s` at 512 tokens, `4.350 tok/s` at 1,500 tokens, and **`6.343 / 4.505 tok/s`** on a live 2-turn `get_weather` tool round trip.

## 1. Preserve and harden both deployed services — current

- Preserve `benchmarks/m44c/` (7B `177`-token exact M31 regression) and `benchmarks/m62/` (14B 4K `m6` benchmark + HTTP worker) untouched as verified baselines.
- Share clean observability and operational safety: bearer auth, idle `18 MiB` CMM teardown checks, `/shutdown` hooks, and strict single-worker exclusion.

## 2. Prefill & CPU tail acceleration (next bounded 14B speedups)

- Currently on 14B M62 (`976.5 ms/cycle`), NPU execution is `353.4 ms` (`36%`) and the 10-layer CPU tail + head is `450.6 ms` (`46%`), while 1,500-token chunked prefill runs at `5.938 tok/s` (`252.6 s`).
- Worth investigating without recompile: asynchronous draft/tail pipelining, INT8/mixed fast paths or cache tuning on Cortex-A76 for the 10 CPU layers (`38..47`), and persistent system-prompt KV prefix caching for faster multi-turn tool/chat TTFT.

## 3. Longer context (`8K`) & coding-quality benchmarking

- **8K feasibility:** M61/M62 showed native KV prefix-aliasing saves significant CMM at 4K (`202 → 176.5 MiB/layer`). Extending to 8K (`8,191` tokens) on one AX8850 would drop NPU layer count further (`~32–34` layers est.) unless NPU KV compression becomes viable in Pulsar2; treat 8K speed/quality as unmeasured until probed.
- **Broad coding evaluation:** Run held-out coding benchmarks (e.g. HumanEval / MBPP subsets) across original BF16, M31 7B, and M62 14B (`38` S4 + `10` INT4) rather than relying solely on 5–6 prompts.

## 4. Learned LittleBit / structured-operator compression — suspended, preserved

- LittleBit V1 binary-factor MLPs and M50–M55 structured operators (pruning, Kronecker, butterfly) did not close the quality-per-CMM gap vs dense S4/INT4 in Pulsar2 (`llm_build` exposes no custom S4/sub-INT4 operator contract).
- Keep all source, manifests, and reports preserved; only resume compilation work if vendor tooling adds native sub-INT4/binary matrix primitives or compressed KV attention.

## 5. Documentation consistency

- Keep [README](../README.md), [Overview](OVERVIEW.md), [Results summary](RESULTS_SUMMARY.md), [Raspberry Pi deployment](RPI_DEPLOYMENT.md), [Getting started](../GETTING_STARTED.md), [Reproducibility](../REPRODUCIBILITY.md), [M44C README](../benchmarks/m44c/README.md), and [M62 README](../benchmarks/m62/README.md) aligned with [DESIGN v0.26](DESIGN.md).
