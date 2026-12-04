# M22I — Rank, Representation, and Optimization Limitation Diagnostics

## Approved execution refinements

- Order: layer 42 first, then layer 04, then layer 06.
- Start with existing checkpoint/history analysis and CPU metrics.
- Evaluate continuous LittleBit latent factors with binarization bypassed when
  the training state is available; label this an unbinarized latent-factor
  diagnostic, not an independently optimized floating-point baseline.
- Compare arbitrary rank-3712 FP32 factors against weight-space SVD on identical
  activation rows. Use a common frozen teacher down projection before any
  matched joint/down-compensation comparison.
- Run GPU work sequentially only after resource checks and report layer-42
  diagnostics before proceeding.

## Gate

No additional expensive GPU experiment is launched by this plan. Existing
M22H down-compensation and INT4 evaluations are complete. M22I begins only
after review of this plan and preservation of the accepted V1 artifacts.

## Corpus and provenance

Use the hash-verified source tree and
`results/m22h/recovered_sources/source_remapping.json`. Activation replay must
hash the repository extractor files, not transient container paths. Keep the
raw sources, token IDs, sequence hashes, split manifests, tokenizer metadata,
and extraction configuration in the isolated M22H tree.

The streaming extractor measured 675.8 MiB peak GPU memory while replaying
through layer 42. It reproduced retained layer-06 and layer-42 test tensors
bit-exactly.

## Comparisons

For layers 04, 06, and 42, evaluate gate and up projections independently and
then the SwiGLU hidden output and final MLP output:

1. Dense teacher.
2. Weight-space truncated SVD at rank 3712.
3. Trainable floating-point rank-3712 factors optimized on real activations.
4. Historical LittleBit binary rank-3712 factors.

Floating-point factors are diagnostic controls only. They must not be exported
as deployment replacements.

Use identical train/validation/test activation splits. Report weight and
activation-relative L2, mean/median/RMS token error, P90/P95/P99, cosine,
hidden error, final MLP error, energy-quantile error, storage bytes, and MACs.
Where full matrices would exceed the memory budget, use chunked randomized
SVD and sampled activation rows with explicit sample hashes.

## Optimization diagnostics

Extract initial Joint-ITQ metrics, convergence histories, best-validation
step, final-step error, gradient clipping events, and gate/up functional
sensitivity separately. Compare the historical 1000-step projection budget
and 2000-step joint budget without changing rank or representation.

The first decision point is whether binary layer-06 and layer-42 curves are
still improving at the final budget. If they are, run only a bounded budget
extension after review; if they plateau while floating-point controls remain
better, attribute the residual primarily to representation/rank rather than
optimizer duration.

## Resource estimates

- CPU SVD/activation diagnostics: approximately 2–8 GiB RAM with sampled
  rows; 10–60 minutes per layer depending on rank and projection.
- Full floating-point factor fitting: approximately 4–8 GiB GPU memory and
  2–6 GiB checkpoint storage per layer/configuration.
- Historical binary training: approximately 4.3 GiB peak GPU memory and
  approximately 1.7 GiB per full joint checkpoint.
- Preserve at least 15 GiB free disk; do not start if that threshold is not
  met.

## Scientific decision criteria

- **Insufficient rank:** floating-point rank-3712 activation error remains
  high and increases materially at difficult layers.
- **Binary representation:** floating-point rank-3712 is substantially better
  while optimization is converged.
- **Initialization:** Joint-ITQ starts far from the fitted floating-point
  control and later convergence is sensitive to initialization.
- **Optimization budget:** validation loss is still decreasing at the final
  historical step.
- **Training objective:** standalone gains do not survive joint/down
  compensation, as observed for M22H.
- **Activation distribution:** energy-weighted and per-token rankings disagree
  strongly, or source/domain splits explain the layer differences.

No single explanation should be generalized across layers without the
matched measurements.
