# Licensing and third-party attribution

LittleBit.AXCL contains independently authored experimental source code for coding-model compression, native AX8850 inference and a local API. The repository's own independently authored material is distributed subject to its declared [LICENSE](../LICENSE); third-party models, training sources, hardware SDKs and tools retain **their own** terms. Neither this repository nor its documentation grants rights to redistribute vendor binaries, models or weights.

## SamsungLabs LittleBit (historical compression research)

- Source: https://github.com/SamsungLabs/LittleBit
- Research revision: `ef9ec709ad40aa1efb46287a96198519e51bfe06`
- Upstream license at the inspected revision: **CC BY-NC 4.0**. Its noncommercial restrictions remain applicable to relevant reused material; commercial reuse is **not** authorized by this project.
- Used for Joint-ITQ/binary-factorization/QAT research. The current native 7B model **does not execute those learned binary-factor weights**. The upstream source tree is not bundled here.

## Qwen2.5-Coder model checkpoints

- Original Qwen2.5-Coder-14B-Instruct teacher and older S4 experiments: https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct
- Current 7B target source: https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct
- Current 0.5B draft source: https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct

Qwen2.5-Coder upstream checkpoints are published under **Apache 2.0** as recorded for the model family, but users must check the specific model repositories, their current model cards, notices and pinned revisions before any redistribution. RTN conversion and vendor AXModel compilation do not eliminate upstream attribution and redistribution conditions. Original weights, converted checkpoint weights and compiled AXModels are **not** shipped here.

## AXERA / M5Stack and external build tools

- AXERA platform: https://github.com/AXERA-TECH
- Vendor Pulsar2 4.2 and 7.0-patch1, AXCL, AXEngine, SDK, firmware and drivers are installed separately; they are **not** part of the repository's Apache license and are **not redistributed here**. Rights to redistribute compiled AXModel artifacts remain unverified.
- The Pi hardware is M5Stack LLM-8850AI / AX8850. No affiliation, endorsement or warranty is implied.

## Later-model investigations

M47 includes analysis of publicly listed Qwen3.5-9B checkpoint metadata and third-party GPTQ model packaging. This research **does not** include, release or endorse those model weights. Before distribution or reuse of any resulting 9B checkpoint, inspect original and derived model licenses, attribution, model-card restrictions and compiler terms separately.

## Dataset / published experimental evidence

Some historical activation data were derived from Python standard library sources and system headers. The original source licenses and redistribution rights need separate review before publishing corpora or extracted activations. Benchmark metrics are empirical observations under specified conditions, not general performance guarantees, and the research is not peer reviewed.
