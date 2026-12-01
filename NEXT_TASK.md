# Next engineering tasks

## OMEN — M16A, proposed

- [ ] Recover original BF16 responses from `evaluation/results/baseline_14b.log`; preserve the incomplete JSON separately.
- [ ] Verify dependencies and remove approved ephemeral artifacts; retain best checkpoints, manifests, logs and results.
- [ ] Export packed gate/up factors, FP32 scales, signed INT4 G32 down weights and FP16 group scales with provenance and hashes.
- [ ] Implement independent inference loading and verify exact reconstructed factors, scales and down weights; reproduce validation/test metrics.
- [ ] Measure serialized size; update overview and design.

## OMEN — M17

Compress layers 2 and 3 sequentially using manifest replay, independent projection QAT, joint functional QAT, residual calibration and compensated down training. Validate cumulative four-layer behavior and coding generation. Use unique result paths, completion markers and sequential cleanup. Preserve a fresh independent final evaluation corpus.

## Raspberry Pi — separate Copilot workstream

Complete extended conventional versus persistent-KV equivalence, boundary and reset checks, and sustained telemetry. Preserve the conventional fallback. Do not assume the initial persistent-cache results establish broad equivalence or LittleBit integration.

## Later milestones

M18: eight compressed MLPs; M19: sixteen; M20: thirty-two; M21: forty-eight. Advance only after quality and storage gates. Physical packed execution, attention integration and end-to-end memory/latency remain separate acceptance gates.
