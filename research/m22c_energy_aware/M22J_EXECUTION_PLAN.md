# M22J — Activation-Aware Binary Initialization

## Objective

Test whether activation-aware factor orientation improves binary QAT while
preserving rank 3712, the existing LittleBit binary representation, scale
format, compact storage budget, and production arithmetic.

## Controlled configurations

**A — Historical control.** Teacher-weight truncated SVD, 10-iteration
Joint-ITQ initialization, then existing binary QAT.

**B — Activation-fitted initialization.** Fit arbitrary FP32 rank-3712
factors on the recovered real-coding activation training split. Apply the
existing Joint-ITQ/binary initialization procedure to the fitted product,
then run identical binary QAT. This must not be implemented as direct sign
conversion of the FP32 factors.

**C — Activation-aware basis optimization.** Starting from the fitted FP32
factors, optimize only an admissible factor basis/orientation before binary
QAT, using a fixed product target and an activation-weighted objective.
Retain the same rank, binary factors, scales, and compact export format.
Run C only if the basis parameterization and product-preserving constraints
are verified first.

## Evaluation

For each configuration, record initial and final projection metrics, validation
checkpoint step, convergence, gradient clipping, hidden SwiGLU error, final
MLP error, mean/median/RMS token error, P95/P99, cosine, energy quantiles,
common frozen-teacher-down results, compensated FP32-down results, and
simulated INT4-G32 results. Test data is reserved for final evaluation.

Use the same activation rows, batch order, seed, optimizer, learning rate,
1000-step projection budget, 2000-step joint budget, and 1000-step down budget.
Preserve full continuous states and compact exports separately.

## Integrity requirements

- Verify product-preserving transformations numerically before QAT.
- Record SVD oversampling, power iterations, seed, residual, and precision.
- Compare post-training sign conversion only as a sensitivity diagnostic, never
  as a trained binary result.
- Confirm packed exports decode through the production-style binary path.
- Do not compare a compensated binary result against an uncompensated FP
  result without labeling the stages.

## Resource and storage estimate

Layer-42 FP controls used 4.65 GiB peak VRAM; matched FP joint/down used
5.75 GiB. Binary QAT is expected to remain below approximately 4.5 GiB.
Continuous projection checkpoints are approximately 853 MiB each; retain only
best/final states plus compact exports after metric and hash verification.
Each configuration is expected to require 2–4 GiB temporary storage.

Start only with at least 15 GiB free disk, one GPU process, and no competing
HumanEval workload. Run layer 42 first and return its complete results before
considering layers 04 or 06.
