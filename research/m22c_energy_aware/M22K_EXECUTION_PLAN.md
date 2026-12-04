# M22K — Alternating Binary Optimization Diagnostics

## Status

Prepared after the accepted negative M22J result. No M22K GPU training is
authorized by this plan alone. Layer 42 remains the only target; layers 04 and
06 and HumanEval remain deferred.

## Evidence from the inexpensive audit

`results/m22k_binary_audit.json` audits all retained M22J A/B/C projection
checkpoints without using CUDA.

`LittleBit/quantization/functions/binary.py` defines the exact STE surrogate:

```text
forward: sign(x), with zero mapped to +1
backward: grad_output for -1 < x < 1; zero outside and at the endpoints
```

The latent factors are not clipped, projected, or otherwise constrained by the
LittleBit module. U and V values in the retained projection-best checkpoints
are entirely inside the STE active interval, so their current surrogate
derivatives are active for 100% of elements. The scale vectors `u1`, `u2`,
`v1`, and `v2` are ordinary trainable continuous parameters and are not
binarized.

The retained histories contain losses and validation errors only. They do not
contain per-step latent tensors, optimizer states, gradients, or scale
trajectories. Consequently, exact sign-flip rates over all training steps,
gradient distributions, sign-stabilization time, and whether scales continue
improving after stabilization cannot be recovered retrospectively. The audit
does provide a bounded checkpoint comparison: between the projection-best and
joint-best checkpoints, U/V sign differences range from 1.87% to 4.68% across
the tested configurations and branches. This is not a training-time flip rate
and must not be interpreted as one.

Projection histories show validation saturation or regression after their best
steps: historical gate/up best at steps 500/500, activation-ITQ at 700/500,
and activation-balance at 500/500. This establishes saturation at the
validation-metric level, not sign stabilization.

## Phase 1 — Matched projection controls

Use the historical layer-42 gate and up projection-best checkpoints as the
common starting point. Use the same recovered train/validation rows, batch
ordering, AdamW settings, gradient clipping and total step budget as historical
M22J. Select checkpoints using validation only.

### A — Simultaneous STE continuation

Continue optimizing all six factor/scale parameter groups with the existing
LittleBit forward path and `STEBinary`. This is the matched control.

### B — Alternating U/V optimization

Alternate fixed-length phases while preserving the total number of optimizer
steps:

1. optimize U and all scale vectors with V frozen;
2. optimize V and all scale vectors with U frozen;
3. repeat until the matched budget is exhausted.

The first diagnostic should use 100-step phases and 1000 total steps. A second
phase schedule is only justified if the first result is sensitive to phase
length. Scales remain trainable in both phases because freezing them would
confound factor alternation with scale optimization.

### C — Scale-only optimization

Freeze U and V at their historical projection-best binary-QAT latent values and
optimize only `u1`, `u2`, `v1`, and `v2` for the matched 1000-step budget.
Forward evaluation must continue to quantize U/V through the actual STE binary
path, not through an FP32 latent product.

### D — Targeted discrete sign optimization

Do not launch unless A-C show a reproducible projection improvement. The
candidate method is minibatch block-coordinate sign search: propose sign flips
for bounded blocks of U or V, evaluate the actual binary forward loss, accept
only validation-independent training-loss improvements, and periodically
recompute validation. Use fixed small blocks and a strict proposal budget.
This is a discrete diagnostic, not a claim of differentiable QAT, and must
report accepted proposals, attempted proposals, sign-change counts and cost.

## Metrics and acceptance criteria

For gate and up independently, record:

- initial, best-validation and final projection relative L2;
- mean, P95 and P99 per-token error and cosine;
- U/V sign balance and sign changes from the common starting checkpoint;
- latent magnitude and STE-active fractions;
- scale norms and change from the starting checkpoint;
- wall time, peak VRAM, checkpoint bytes and training steps.

A candidate proceeds to joint evaluation only if it improves the held-out
projection validation metric over A and does not regress materially on test
data. The selected candidate must then complete joint SwiGLU QAT, dense FP32
down compensation, and simulated INT4-G32 evaluation using the existing
production-style representation. No local projection win is sufficient by
itself.

## Missing improved-SVD and genuine basis controls

The M22I oversampled SVD factors already exist, but no binary QAT initialization
was run from them. A missing improved-SVD control would require two projection
jobs, 1000 steps each, then the same joint/down pipeline if it passes the
projection gate. It should be run sequentially and is estimated at less than
the M22J A/B/C projection cost, with roughly 0.9 GiB transient checkpoint
storage if only selected compact states are retained.

Genuine activation-aware structured basis optimization remains separate from
diagonal balancing. The first bounded candidate is a product-preserving
block-diagonal orthogonal rotation applied to activation-fitted factors, with
small blocks (4 or 8) and a shared rotation:

```text
U' = U R
V' = R^T V
```

The unquantized FP32 product must be verified before and after the transform.
The transformed factors must then pass the native LittleBit scale extraction,
binary QAT and packed-forward audit. A 2x2 Givens sweep is a lower-cost
alternative; unrestricted 3712 x 3712 optimization is explicitly excluded.
Expected cost is one CPU/GPU preparation pass plus one or two projection QAT
jobs per branch; do not retain full continuous states unless the compact
checkpoint and metrics justify them.

## Resource gates and storage accounting

The previous M22J run briefly fell below the 15 GiB free-space floor because
the gate considered only initial free space and not projected artifact growth.
M22K must use:

```text
required_free =
    15 GiB
  + projected_peak_checkpoints
  + projected_evaluation_outputs
  + 20% safety headroom
```

Run one GPU job at a time. Before each job, calculate actual sizes from the
selected checkpoint schema and reserve output space. Keep only validation-best
state, compact deployment evidence, histories and result JSON after verification;
remove final/unselected duplicates only after hashes and metrics are recorded.
Abort before launch if the formula is not satisfied, or if RAM/VRAM pressure,
swap, thermal, power or I/O errors appear.

## Deliverables

- `results/m22k_binary_audit.json` — completed CPU-only artifact audit.
- Per-branch M22K projection histories and compact checkpoints.
- A completed `M22K_REPORT.md` only after measured GPU results exist.

No production artifact, deployed rank, binary representation, scale format,
storage budget, or physical inference operation may change.
