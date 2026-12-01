# LittleBit.AXCL roadmap

Updated: 2026-12-01

## Goal

Make capable coding models accessible on inexpensive Raspberry Pi hardware, with or without an AX8850 accelerator. Preserve accuracy while reducing memory requirements and improving inference speed.

This roadmap describes priorities, not authorization to start workloads. See [NEXT_TASK.md](NEXT_TASK.md) for immediate tasks, [HANDOVER.md](HANDOVER.md) for current state, and [DESIGN.md](DESIGN.md) for technical evidence.

## 1. Qwen2.5-Coder-14B compression — in progress

- Complete and verify compact MLP artifacts for all 48 layers, accounting for the legacy layer-zero format.
- Evaluate cumulative error, held-out language-model accuracy and coding ability against the original model.
- Identify sensitive layers and adjust rank or precision if necessary.
- Preserve reproducible validation and weight checksums.

## 2. AX8850 acceleration — next, compilation gated

- Preserve the validated paging-free baseline: 42 resident NPU layers, six ARM INT4 layers, CPU output head, persistent device KV, 1.795 warm decode tokens/s.
- Compare runtime-packed binary Gather, constant packed binary, constant S8 factors, dense S4 control, documented native lower-bit operators and constant S4 factors where accessible.
- Investigate duplicate V passes, fusion, tiling and NPU INT4 down projection.
- Measure physical latency, CMM, accuracy, thermal stability and compiled storage separately from compiler cost estimates.
- Target all 48 layers resident on the NPU, no paging, and throughput exceeding the baseline. Consider NPU output head if memory and performance permit.
- Do not assume compact NPZ storage translates directly into CMM savings or native binary execution.
- New Pulsar2 builds require explicit approval after compression completes; coordinate OMEN GPU and disk access.

## 3. Qwen2.5-Coder-7B-Instruct — planned after 14B

- Establish a conventional S4 baseline on the AX8850.
- Adapt LittleBit rank, calibration and training to the 28-layer architecture.
- Compare conventional and compressed 7B and 14B models using consistent accuracy, throughput and memory benchmarks.

## 4. N7 model — planned

- Retain N7 as an explicit research target (not N8).
- Recover earlier N7 requirements and confirm the exact checkpoint and architecture before implementation.
- Assess LittleBit compression, AX8850 compatibility and CPU-only feasibility.
- Detailed N7 specifications remain to be confirmed.

## 5. Raspberry Pi CPU-only backend — planned after NPU proof

- Support Raspberry Pi users without an NPU.
- Reuse existing packed binary ARM NEON kernels, INT4 attention/down/head kernels and CPU KV handling.
- Preserve packed weights; avoid full-model FP32 expansion.
- Validate complete CPU-only inference and sustained memory bandwidth, thermal behavior, accuracy and throughput for 7B and 14B; assess N7 when specified.
- Existing isolated ARM MLP measurements are comparative evidence, not full-model performance.
- Do not resume ARM optimization during the current AX8850 milestone.

## 6. Unified portable runtime — planned

- Share a canonical compact weight format, with backend-specific compiled or repacked representations.
- Provide consistent inference interfaces, hardware detection and explicit backend selection.
- Validate numerical agreement and document backend-specific limitations.

## 7. Deployment and publication — planned

- Reproducible benchmarks, installation instructions and hardware requirements.
- Review upstream licenses and vendor redistribution permissions before releasing weights or compiled models.
- Eventual chatbot integration, without disrupting existing services.

## Working arrangements

ChatGPT guides user-executed OMEN compression and accuracy research. Copilot handles Raspberry Pi/AX8850 investigations and authorized compiler experiments, coordinated with OMEN workloads. Keep validated runtimes and evidence intact. No service changes, dependency upgrades or publication without approval.

Update this roadmap after major milestones or agreed changes in direction.
