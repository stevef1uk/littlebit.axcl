# M22A V2 recovery experiments

Priorities are hypotheses, not promised gains. All experiments must preserve
the V1 artifacts and use fresh filenames.

| Priority | Experiment | Expected benefit | Storage | GPU/validation | AX8850 fit |
|---|---|---|---|---|---|
| 1 | Re-evaluate retained V1 with per-token/outlier diagnostics | Identify whether aggregate L2 is misleading | 0 | CPU first; then held-out and full-model sensitivity | Neutral |
| 2 | Layer-specific gate/up rank allocation, starting with 6, 12, 38–44 | High if capacity mismatch is causal | Redistribute fixed total rank; no increase required | Train selected layers; complete MLP and HumanEval | Good if total payload fixed |
| 3 | Unequal gate/up ranks, prioritizing up in layers 5–7 and 40–44 | Medium/high; directly targets observed branch asymmetry | Fixed total rank or small increase | Projection + joint + complete MLP tests | Good |
| 4 | Warm-start or improved binary initialization, with best-checkpoint selection | Medium; may improve difficult layers without runtime cost | None | GPU training on representative easy/bad layers | Excellent |
| 5 | Student-activation/progressive distillation | Medium/high for full-model quality | None | Requires propagated student activations and full-model eval | Excellent |
| 6 | Calibration/outlier-aware activation quantization | Medium; likely helps residual and range mismatch | None | Quantization ablations, saturation and token tails | Excellent |
| 7 | Better compensating dense down training | Low for layers where upstream error dominates; medium for good layers | None if same INT4 format | FP32/INT4 decomposition and full-model sensitivity | Excellent |
| 8 | Selective dense INT4 fallback for sensitive layers | High quality benefit, but only if sensitivity confirms | Adds roughly dense INT4 layer payload | Restore one layer at a time; HumanEval | Compatible, storage tradeoff |
| 9 | Outlier-channel/mixed precision | Potentially high, storage increase | Small metadata/extra channel payload | Channel ablation and deployment arithmetic check | Needs AX8850 support |
| 10 | Alternative compression for resistant layers | Potentially high but largest scope | Layer-specific | New method training and numerical/full-model validation | Unknown |

Do not choose restoration layers from local L2 alone. First run selective
full-model sensitivity (original or INT4 MLP at one layer, all else V1), then
rank candidates by change in logits/HumanEval. A no-extra-storage path is
priority 2–6; fallback and mixed precision are controls if quality cannot be
recovered.
