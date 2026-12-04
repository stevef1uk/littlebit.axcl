# M22A — Overnight compression failure investigation

**Status:** experimental research report; generated 2026-12-01.  
**Scope:** read-only investigation of retained V1 evidence.  
**Classification vocabulary:** CONFIRMED, SUPPORTED HYPOTHESIS, UNVERIFIED,
BLOCKED, NOT COMPARABLE.

## Executive findings

**CONFIRMED:** standardized layers 1–47 have the same compact format, rank
3712, dimensions 5120→13824, two residual passes `[2,1]`, INT4 G32 down
projection, 4096-token validation/test splits, and 54.935546875 MiB payload.
The complete held-out test relative L2 mean is 51.2943% across these layers.
Layer 0 is legacy and excluded from this aggregate.

**CONFIRMED:** the main failure is upstream binary-factor/SwiGLU
approximation, not final INT4 down quantization. For layer 42, the held-out
test values are: gate 43.82%, up 57.42%, joint MLP 69.24%, residual MLP
69.32%, compensated FP32 69.14%, and compensated INT4 G32 69.45%. INT4 adds
only 0.32 percentage points to compensated FP32. For layer 4, the analogous
values are gate 3.84%, up 14.87%, joint MLP 3.87%, residual MLP 4.73%,
compensated FP32 3.79%, and INT4 G32 5.25%; INT4 adds 1.46 points.

**SUPPORTED HYPOTHESIS:** layer 5→6 is a real layer-dependent factorization
and optimization discontinuity. Layer 5 test MLP is 5.81%; layer 6 is
46.81%. Both use the same standardized pipeline and rank. Layer 6 gate remains
good at 6.19%, but up is 28.68% and down training starts from a much poorer
upstream target. No common pipeline parameter changes were found in the
retained automation records.

**CONFIRMED:** layers 38–44 are a contiguous difficult region, peaking at
layer 42 (69.45%); layers 46–47 improve to 38.57% and 35.27%. Layer 27 is an
isolated improvement at 38.55%, better than neighboring layers 24–32 but
still not a low-error layer. Local error alone does not establish full-model
sensitivity.

## 1. Asset inventory

The machine-readable inventory is `asset_inventory.json`; the exact command
was:

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python research/m22a_layer_analysis/scripts/inventory_metrics.py
```

Retained roots and sizes at inventory time:

| Root | Files | Bytes | Availability |
|---|---:|---:|---|
| `training/evaluation` | 731 | 4,128,390 | stage JSON and histories, layers 1–47 |
| `training/logs/automated_v1` | 660 | 2,892,156 | text logs, layers 4–47 |
| `training/automation_v1` | 791 | 452,810 | 44 completion records and cleanup records |
| `training/checkpoints` | 41 | 39,385,103,520 | selected checkpoints only |
| `training/activations` | 354 | 16,108,003,996 | held-out test for layers 1–47; train/validation retained only for layers 1–4 |
| `training/activations/streaming_teacher_v1` | 1 | 419,433,285 | residual state |
| `models/littlebit_compact_v1` | 141 | 2,707,726,338 | manifests, validation and weights for layers 1–47 |

Layer 0 has no V1 compact manifest. Its legacy evidence remains in earlier
reports/logs and is **NOT COMPARABLE** to the standardized table.

Cleanup behavior is confirmed by `training/compress_all_layers.py`: after
successful export it removes intermediate best/final projection, joint and
dense-down checkpoints and train/validation residual activations while
retaining held-out real-coding test activations, compact weights, manifests,
metrics and logs. Missing assets therefore require regeneration; this report
does not regenerate them.

## 2. Comprehensive metrics

`layer_metrics.csv` has one row for each layer 0–47 and preserves separate
fields for projection relative RMSE, joint relative error, residual error,
complete-MLP variants, cosine, steps, histories, duration, sizes and
provenance. `layer_metrics.json` retains the source JSON objects.

The comparable complete test values include:

| Layer | Complete test L2 | Test cosine | Gate RMSE | Up RMSE |
|---:|---:|---:|---:|---:|
| 1 | 15.88% | 0.9921 | 0.85% | 4.36% |
| 4 | 5.25% | 0.9581 | 3.84% | 14.87% |
| 5 | 5.81% | 0.9324 | 5.24% | 28.20% |
| 6 | 46.81% | 0.9105 | 6.19% | 28.68% |
| 7 | 51.35% | 0.8732 | 7.77% | 41.28% |
| 12 | 59.10% | 0.8232 | 39.94% | 57.06% |
| 27 | 38.55% | 0.8033 | 36.34% | 51.69% |
| 38 | 61.06% | 0.7936 | 37.15% | 54.23% |
| 41 | 68.96% | 0.7387 | 43.00% | 57.28% |
| 42 | 69.45% | 0.7406 | 43.82% | 57.42% |
| 43 | 67.20% | 0.7591 | 42.22% | 55.28% |
| 47 | 35.27% | 0.9165 | 25.15% | 26.63% |

The full table, not this abbreviated view, is authoritative.

## 3. Convergence investigation

**CONFIRMED:** all layers have retained per-stage histories with 11 projection
points, 21 joint points, and 11 down points. Standardized runs use 1000
projection steps, 2000 joint steps, and usually 1000 down steps, but selected
checkpoints vary by layer.

For the requested layers:

| Layer | Gate best/final step | Up best/final step | Down best/final step |
|---:|---:|---:|---:|
| 4 | 900 / 1000 | 1000 / 1000 | 1000 / 1000 |
| 5 | 900 / 1000 | 900 / 1000 | 1000 / 1000 |
| 6 | 800 / 1000 | 700 / 1000 | 600 / 1000 |
| 27 | 500 / 1000 | 500 / 1000 | 1000 / 1000 |
| 41 | 500 / 1000 | 500 / 1000 | 1000 / 1000 |
| 42 | 500 / 1000 | 500 / 1000 | 1000 / 1000 |
| 43 | 500 / 1000 | 500 / 1000 | 1000 / 1000 |
| 47 | 700 / 1000 | 800 / 1000 | 1000 / 1000 |

The last-quarter validation error changes are small and often negative
(regression) on difficult projection stages. This supports early checkpoint
selection and optimization plateau/instability, but **does not confirm** that
more steps would solve the problem. Joint training improves the nonlinear
SwiGLU target substantially in many cases, yet cannot compensate for layers
whose branch approximations are already poor. Source: `history.json` files,
automation logs, and the `histories`/`logs` fields in `layer_metrics.json`.

## 4. Error decomposition

The stages are not additive; values below are matched held-out measurements,
not independent causal contributions.

| Layer | Ideal joint MLP | Residual MLP | Compensated FP32 | Compensated INT4 G32 |
|---:|---:|---:|---:|---:|
| 4 | 3.87% | 4.73% | 3.79% | 5.25% |
| 5 | 4.57% | 5.08% | 4.47% | 5.81% |
| 6 | 47.02% | 47.51% | 46.38% | 46.81% |
| 27 | 39.16% | 39.29% | 38.14% | 38.55% |
| 41 | 68.83% | 68.92% | 68.65% | 68.96% |
| 42 | 69.24% | 69.32% | 69.14% | 69.45% |
| 43 | 67.10% | 67.19% | 66.86% | 67.20% |
| 47 | 35.91% | 36.14% | 34.12% | 35.27% |

**CONFIRMED:** worst layers primarily suffer at binary projection/SwiGLU
capacity and optimization. **SUPPORTED HYPOTHESIS:** residual quantization and
down INT4 are secondary, although they matter materially for already-good
layers.

## 5. Activation distributions and outliers

**BLOCKED:** the required per-token norms, per-channel RMS, percentiles,
kurtosis, concentration and error-after-top-1%-token analysis was not run.
HumanEval was active with exclusive GPU access, approximately 26 GiB
MemAvailable at inventory, 3.8 GiB swap used, and high CPU/RAM utilization.
The optional bounded script is present at
`scripts/activation_diagnostics.py`; it refuses to run while HumanEval is
detected and does not alter source data.

Available metadata is not a substitute for tail analysis. For example,
selected activation RMS/min/max (test) are:

| Layer | RMS | Min | Max |
|---:|---:|---:|---:|
| 4 | 0.7060 | -34.75 | 23.75 |
| 5 | 0.6883 | -76.50 | 60.25 |
| 6 | 0.7968 | -84.00 | 67.00 |
| 27 | 0.3307 | -6.91 | 37.00 |
| 41 | 0.6726 | -23.88 | 22.50 |
| 42 | 0.6968 | -23.38 | 22.38 |
| 43 | 0.7384 | -26.63 | 25.00 |
| 47 | 1.0167 | -37.75 | 50.50 |

These are source summaries from `training/activations/layer_XX/real_coding_v1/summary.json`;
they cannot establish whether high-energy tokens dominate relative L2.

## 6. Calibration and quantization

**CONFIRMED:** manifests use FP32 gate/up scales, dynamic residual passes
`[2,1]`, and signed INT4 down scales with group size 32. Compact validation
marks calibration and weight export exact. The complete-evaluation JSONs
separate original/compensated FP32, INT4 G32, and ideal-packed variants.

Layer 4 demonstrates the calibration/down pattern: compensated INT4 G32 is
5.25% versus compensated FP32 3.79%, while layer 42 is 69.45% versus 69.14%.
Thus the down quantizer is not the explanation for the 5→6 failure.

**UNVERIFIED:** saturation/clipping rates, rank-space scale distributions,
static-U suitability, and validation/test calibration mismatch require tensor
processing or retained checkpoint arrays and were not run.

## 7. Rank suitability and pipeline audit

**UNVERIFIED:** no full dense matrices were loaded, no SVD was performed, and
no binary factor was expanded. Existing manifests confirm uniform rank 3712
and identical array shapes. The observed layer dependence is consistent with
rank suitability, singular-value structure, branch imbalance, or binary-factor
redundancy, but the retained evidence cannot distinguish them.

**CONFIRMED:** source audit found standardized layer indexing in
`stream_teacher_activations.py`, `train_layer_projection.py`,
`train_layer_swiglu_joint.py`, `evaluate_layer_complete_mlp.py`, and
`export_compact_mlp.py`. Automation calls the same stage sequence for layers
4–47 and records layer-local commands. All held-out datasets use 4096 tokens
and the same corpus manifests. No confirmed 5→6 indexing, packing, or
checkpoint-selection defect was found.

**UNVERIFIED:** this is not proof of no defect. A separately reviewable audit
should recompute source/checkpoint hashes and compare one layer through every
stage without changing V1.

## 8. Answers and next actions

1. **Why do layers differ?** Most likely layer-specific binary factor
   suitability/optimization, with up projection often limiting. This is
   supported by branch and stage metrics; exact mechanism remains unknown.
2. **Supported explanations?** Upstream branch error, nonlinear interaction,
   and limited down compensation are supported. Outlier domination and
   spectral causes are unverified.
3. **Pipeline defect?** No confirmed defect; standardized schemas and
   provenance are consistent. A defect is not ruled out.
4. **Largest degradation stage?** Binary gate/up to joint SwiGLU for bad
   layers. INT4 down is largest visible incremental cost in good layers.
5. **No-size-increase improvements?** Adaptive gate/up rank allocation at fixed
   total rank, better initialization/checkpoint selection, outlier-aware
   calibration, and propagated-student distillation.
6. **GPU experiments tomorrow?** Run outlier diagnostics first, then fixed-size
   adaptive-rank and unequal gate/up ablations on layers 6, 42 and 47, then
   selective full-model restoration sensitivity before choosing fallbacks.
7. **Unknown?** Full-model sensitivity, activation tails, spectral structure,
   exact saturation, and whether local improvements transfer to HumanEval.

LittleBit V1 and all pre-existing research assets remain untouched.
