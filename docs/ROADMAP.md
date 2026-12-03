# LittleBit.AXCL roadmap

**Updated: 3 December 2026.** This is a research prioritization document, **not authorization to run expensive compilations, modify firmware, train models or deploy changes.** Actual measurements and design decisions are in [DESIGN v0.23](DESIGN.md).

## Current working result

The single-AX8850 Pi runs fully NPU-resident Qwen2.5-Coder-7B with a resident 0.5B speculative draft, native C++ AXCL inference and an OpenAI-compatible API. M44C achieved **7.774 decode t/s across three reference prompts** with 177 token IDs identical to M31; M48A–D verified one complete external tool round trip. Performance is workload- and prefix-dependent. 8 t/s at 8K context is not yet proven.

## 1. Preserve and make the 7B service reproducible — current

- Preserve the validated `benchmarks/m44c/native.cpp`, Python server, tool protocol and 177-token `reference.json`. Regression mismatch is a failure, never an invitation to rewrite reference IDs.
- Document the optional M45 RTN-INT4 draft accurately: successful build and reference validation, but no meaningful matched end-to-end throughput improvement demonstrated.
- Improve one-request prompt prefill latency and reduce repeated tokenizer/template processing only when controlled measurements justify work; 294-token tool replies currently require long native prefill.
- Maintain clear metrics: prompt vs decode t/s, total and TTFT, speculative acceptance, CMM, cleanup and thermal conditions.
- Keep API secret private; tool execution must stay with client unless explicitly designed and permissioned. Test additional tool-calling cases and agent interoperability with bounded costs.

## 2. Longer useful context and consistent throughput — next hypothesis

- Goal: at least **8 tokens/s at 8K context**, preferably 10, with capable coding quality; an 8K service matters more than a short-context peak.
- Investigate 512-position speculative-prefix ceiling and correct KV/prefix updates first. Do not equate 2K target capacity with an 8K deliverable.
- Prior long-prefix group tests at 8K showed small hidden-state numerical differences and increasing latency. Resolve those before claiming long-context correctness.
- New full model/large prefix compilations need a clear unanswered question, expected cost and explicit approval. Preserve existing settings; do not change parallelism, quantization or context silently.

## 3. Larger models: feasibility before compilation — active M47

- Prefer a capable model larger than 7B, ideally 14B or better, without sacrificing usable speed or broad coding quality.
- Historical compiled Qwen2.5-Coder-14B full48+head cannot fit the AX8850 entirely resident with its original weights and buffers; 42 NPU+6 CPU sustained roughly 1.795 t/s.
- M47 Qwen3.5-9B GPTQ checkpoint metadata has been inspected **by safetensors headers only**. Vision/MTP separation, Qwen3.5 hybrid architecture compatibility, full-vocabulary head placement and actual device footprint are unverified.
- Before any overnight build: verify downloaded checkpoint hashes/packing, inspect supported compiler architectures, make a small representative build only if likely to answer a material unknown, then estimate memory and performance from actual loaded graphs.
- Do not infer inference feasibility solely from checkpoint file sizes or projected NPU bandwidth. Avoid changing drivers/firmware or involving multiple accelerators.

## 4. Learned LittleBit compression — suspended, preserved

- Historical 14B layer-wise binary-factor compression produced compact MLP payloads, but later-layer quality and physical integration did not support a practical full 14B service.
- Preserve source, manifests, representative data and negative results. Resume training or graph work only when there is a measured path to system-level quality and throughput improvements, with explicit approval.

## 5. CPU-only / portable backends — not current priority

- CPU-only accelerated binary and INT4 kernels exist as research components; a complete competitive CPU-only 7B/14B inference service is not validated here.
- Consider a common artifact format and portable runtime later, without derailing the single-AX8850 performance goal.

## 6. Documentation and distribution

- Keep [README](../README.md), [overview](OVERVIEW.md), [results](RESULTS_SUMMARY.md), [deployment](RPI_DEPLOYMENT.md), [getting started](../GETTING_STARTED.md), [reproducibility](../REPRODUCIBILITY.md) and [native runtime](../benchmarks/m44c/README.md) consistent.
- Publish reproducibility **scripts and evidence**, not model weights or vendor binaries without explicit redistribution rights; keep API keys and private data out of git.
- Continue to distinguish a working prototype from a supported product, and exact M31 regression agreement from independent model-quality evaluation.

Historical handover/next-task documents should not be treated as operational authority; the live design record and current operator instructions supersede them.
