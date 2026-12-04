# M22I — Initial Layer-42 Diagnostics

## M22H numerical publication

The completed M22H results are published in `M22H_REPORT.md` and the source
JSON files under `results/m22h/down/`. The reviewed layer-42 values are:

| Objective | Validation FP32 | Validation INT4-G32 | Test FP32 | Test INT4-G32 |
|---|---:|---:|---:|---:|
| V1 | 59.4749% | 59.9085% | 69.1036% | 69.4032% |
| Nonlinear gate | 59.4562% | 59.8750% | 69.2338% | 69.5256% |

Validation mean/P95 token error and cosine are respectively:

| Objective | FP32 mean/P95/cosine | INT4 mean/P95/cosine |
|---|---|---|
| V1 | 58.2367% / 72.3392% / 0.80610 | 58.7088% / 72.5725% / 0.80282 |
| Nonlinear gate | 58.1100% / 72.5438% / 0.80641 | 58.5787% / 72.7940% / 0.80317 |

The test values are:

| Objective | FP32 mean/P95/cosine | INT4 mean/P95/cosine |
|---|---|---|
| V1 | 65.7479% / 79.8777% / 0.74401 | 66.1046% / 80.1449% / 0.74098 |
| Nonlinear gate | 65.7663% / 80.2529% / 0.74318 | 66.1224% / 80.4506% / 0.74016 |

## Existing checkpoint analysis

Layer-42 projection histories show ordinary V1 gate validation error improving
from 42.02% at step 100 to a best 38.78% at step 500, then ending at 39.47%
at step 1000. V1 up improves from 55.20% to a best 51.46% at step 500 and
ends at 52.48%. The nonlinear gate run starts at 42.19%, selects its best
checkpoint at step 100, and ends at 44.74%. These are projection metrics only.

Joint histories improve through the historical budget: V1 MLP validation error
starts at 66.86%, reaches 60.71% at step 1700, and ends at 60.78%.
The nonlinear-gate joint run starts at 64.86%, reaches 60.57% at step 1700,
and ends at 60.73%. This is evidence about the tested optimization budget,
not proof of a fundamental representation limit.

The M22H joint/down checkpoints use continuous LittleBit latent factors with
binarization bypassed during their forward diagnostic. They are therefore an
**unbinarized latent-factor diagnostic**, not an independently optimized
floating-point low-rank baseline. The down projection was then separately
compensated and INT4-G32 simulated.

## Resource gate

At the start of M22I diagnostics: approximately 27 GiB RAM available,
11.8 GiB VRAM free with the GPU idle, and 20 GiB disk free. GPU experiments
will remain sequential. The M22H result tree remains preserved.

## Next approved experiment

Run inexpensive CPU layer-42 comparisons first:

1. Teacher and retained compact-V1 activation/per-token metrics.
2. Existing unbinarized latent-factor diagnostic metrics.
3. Rank-3712 weight-space SVD metadata and residual estimate.
4. Activation-optimized arbitrary FP32 rank-3712 factor fitting on identical
   sampled activation rows.

Only after these results are reported should matched frozen-down and joint
functional comparisons be considered. Layer 04 and layer 06 remain deferred.

## Completed first CPU diagnostic

The layer-42 truncated randomized spectrum was recomputed in an isolated
result file, `results/m22i_layer42_spectrum.json`, using
`torch.svd_lowrank` on CPU with `q=64` and `niter=2`. The gate and up
projections captured 4.9246% and 3.1269% of weight-space squared energy,
respectively, in the sampled leading spectrum. This is only a truncated
randomized spectrum and is not a full rank-capacity or functional-rank
conclusion. It motivates the required activation-weighted comparison but does
not by itself establish insufficient rank.

## Layer-42 FP32 rank-3712 controls

The completed run is in
`results/m22i/layer_42_fp_controls_v2/results.json`. It used arbitrary
FP32 factors `(13824, 3712) @ (3712, 5120)`, randomized SVD with
`q=3712`, two power iterations, float32 arithmetic, and 500 AdamW
activation-fitting steps. Peak VRAM was 4.65 GiB and the isolated artifacts
occupy approximately 1.1 GiB.

| Branch/control | Weight L2 | Validation activation L2 | Test activation L2 |
|---|---:|---:|---:|
| Gate SVD | 29.65% | — | — |
| Up SVD | 30.75% | — | — |
| Gate activation-fit | — | 15.34% | 17.54% |
| Up activation-fit | — | 21.09% | 23.89% |

Using a common frozen teacher down projection:

| Representation | Validation hidden | Validation final MLP | Test hidden | Test final MLP |
|---|---:|---:|---:|---:|
| FP32 SVD factors | 37.65% | 36.62% | 39.39% | 38.20% |
| FP32 activation-fit factors | 27.73% | 27.15% | 31.94% | 31.22% |
| Historical compact binary V1 | — | — | 70.13% | 69.45% |
| Retained unbinarized latent V1 | 67.58% | 66.86% | 75.04% | 74.19% |

The compact binary row is the retained V1 CPU audit; its hidden/final test
values are from `results/metric_audit_test_v2.json`. Validation values were
not substituted from the test split. The latent row is the
same common frozen-down diagnostic using retained continuous LittleBit
training-state factors, with binarization bypassed. It is not an independent
FP baseline.

## Post-training factor-binarization sensitivity

Because FP32 factors substantially outperform binary V1, the independent
post-training diagnostic was run on the activation-fitted factors. For each
factor matrix, it replaced values with `sign(x) * mean(abs(x))` using a
per-output-row scale; no QAT or refitting was performed.

| Representation | Validation hidden | Validation final MLP | Test hidden | Test final MLP |
|---|---:|---:|---:|---:|
| FP32 U / FP32 V | 27.73% | 27.15% | 31.94% | 31.22% |
| Binary U / FP32 V | 87.01% | 87.44% | 87.97% | 88.48% |
| FP32 U / Binary V | 82.45% | 82.77% | 83.34% | 83.64% |
| Binary U / Binary V | 95.73% | 95.89% | 96.24% | 96.43% |

This is post-training binarization sensitivity, not achievable binary QAT
performance. It indicates that naive sign conversion of an unconstrained FP
factorization is not a fair substitute for LittleBit QAT.

## M22I gate

Layer 42 now has the required inexpensive and FP32 control results. The
matched FP32 joint optimization and down compensation are complete; layers 04
and 06 remain deferred pending review.

## Completed FP32 joint and down control

The matched FP32 control was then run with the historical 2000-step joint
budget and 1000-step dense down budget. The best joint hidden checkpoint was
step 2000; the down checkpoint was selected from validation. Peak VRAM was
5.75 GiB, elapsed time was 95.2 seconds, and the result tree occupies about
1.4 GiB.

| Stage | Validation | Test |
|---|---:|---:|
| FP32 factors after joint, common teacher down | 26.34% hidden / 25.82% MLP | not separately selected |
| FP32 compensated dense down | 25.86% MLP | 30.37% MLP |
| Simulated INT4-G32 down | 27.33% MLP | 31.59% MLP |

Validation FP32 mean/P95/cosine were 25.49% / 32.35% / 0.96586; test values
were 29.15% / 37.43% / 0.95533. INT4 validation values were
27.04% / 33.45% / 0.96185; test values were 30.45% / 38.41% / 0.95138.
The full histories and metrics are in
`results/m22i/layer_42_fp_joint_down/results.json`.

## SVD numerical integrity and binary-forward verification

The initial rank-3712 randomized SVD used `q=3712`, two power iterations,
float32 arithmetic, and no oversampling. An isolated integrity run changed
both settings: it used `q=3840` (128 oversampling) and four power iterations,
with the same float32 arithmetic. Relative residuals changed from 29.65% to
26.40% for gate and from 30.75% to 27.37% for up. Therefore the observed
improvement is attributable to the combined oversampling and power-iteration
changes, not oversampling alone. The q-equal-rank run is a useful control but
not a numerically converged SVD estimate; the oversampled result is retained
in `results/m22i/layer42_svd_oversampled.json`.

The M22H nonlinear/V1 down-compensation tables used continuous latent factors
with binarization bypassed; they are not production-style binary-forward
results. The historical compact row in this report is instead the separate
production-style CPU audit. That independent audit
decodes packed U/V signs, applies the retained scale vectors and residual
activation quantization, and evaluates the compact arithmetic without calling
the unbinarized training module. This is documented in
`research/m22b_diagnostics/scripts/audit_compact_mlp.py` and
`results/metric_audit_test_v2.json`. It is therefore separate from the
unbinarized latent-factor diagnostic.

## Joint-ITQ implementation audit

The implementation in `LittleBit/quantization/modules/littlebit.py` first
computes a truncated SVD of the teacher weight with
`U0 = U_svd sqrt(S)` and `V0 = sqrt(S) V_svd^T`. With Joint-ITQ enabled it
forms `X = concat(U0, V0^T)`, initializes an orthogonal rotation, and performs
10 alternating iterations:

1. `B = sign(XR)`.
2. Solve the orthogonal Procrustes update using the SVD of `B^T X`.
3. Set `R = V^T U^T`.

The factors are then rotated as `U0 R` and `R^T V0`. The implementation
subsequently rank-one-decomposes the absolute values of each factor to create
the stored scale vectors. Initialization uses teacher weights only; real
activations do not enter Joint-ITQ. Both factors are later optimized jointly
by the QAT loss, but the initialization itself minimizes a binary-hypercube
alignment proxy rather than activation-weighted error.

The freedom `UV = (UR)(R^-1V)` is exact for invertible R; the implemented
rotation is restricted to orthogonal R, preserving the product while
balancing basis orientation. General scale balancing is possible but changes
the binarization geometry and is not part of the historical method.

These are observations of the existing implementation. Activation-fitted
initialization followed by Joint-ITQ or basis optimization is a new M22J
proposal, not existing LittleBit methodology.
