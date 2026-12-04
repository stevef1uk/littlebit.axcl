# M22A handover summary

## Bottom line

**CONFIRMED:** Layers 6–7 and 38–44 are poor primarily because the binary
gate/up approximation is already poor before the final down projection.
Layer 42 is representative: test gate/up packed errors are 43.82%/57.42%,
joint SwiGLU/MLP error is 69.24%/69.24%, compensated FP32 down is 69.14%,
and INT4 G32 is 69.45%. Down quantization adds only 0.32 percentage points.

**CONFIRMED:** Layers 4 and 5 are genuinely good complete-MLP cases, not
merely a down-quantization artifact: test errors are 5.25% and 5.81%.
Layer 4's compensated FP32 error is 3.79%, versus 5.25% after INT4 G32.
Layer 5 follows the same pattern. Layer 27 is an isolated middle-layer
improvement (38.55%), but its gate/up errors remain high, so it is not a
near-perfect layer.

**SUPPORTED HYPOTHESIS:** the 5→6 discontinuity reflects layer-dependent
binary factor suitability and/or optimization landscape, not a single global
INT4-down failure. Layer 6 has good gate error (6.19%) but poor up error
(28.68%), and its dense compensated down still measures 46.38%. The
automation records show identical standardized dimensions, rank, split sizes,
and stage ordering.

**UNVERIFIED/BLOCKED:** exact activation outlier attribution, effective-rank
statistics, singular-value decay, and full-model selective-restoration
sensitivity. Tensor processing was deliberately deferred while HumanEval held
exclusive GPU access and high CPU/RAM utilization.

## Evidence

- `layer_metrics.csv` and `layer_metrics.json`: all 48 layer records,
  separate stage definitions, provenance paths, steps, histories, sizes and
  missing values.
- `asset_inventory.json`: exact retained-file counts and missing/regenerated
  asset classes.
- `REPORT.md`: detailed findings and source artifacts.
- `V2_EXPERIMENT_PLAN.md`: prioritized GPU experiments.

Layer 0 is legacy and is not silently combined with standardized layers 1–47.
The standardized compact payload is 57,607,602 bytes on disk with a
54.935546875 MiB payload for every exported layer.
