# M22M — Mixed-Precision Quantization-Aware Initialization

## Status

M22M root-cause and bounded CPU initialization diagnostics are complete. No
GPU M22M training was launched because none of the inexpensive candidates
produced a numerically credible improvement over the collapsed M22L control.
No production artifact, runtime, NPU service, Raspberry Pi service, or
HumanEval process was modified.

## Root-cause audit

The M22L quantizer is nearest-codebook assignment to
`{-3, -1, +1, +3}`. Its exact decision boundaries are `-2`, `0`, and `+2`.
`torch.argmin` resolves ties toward the lowest code index:

| Input tie | Selected code |
|---|---:|
| `-2` | `-3` |
| `0` | `-1` |
| `+2` | `+1` |

The M22L STE derivative is one for `-3 < latent < 3` and zero outside. This
is wider than the binary STE interval `-1 < latent < 1`, so the implementation
does permit gradients near the outer levels.

The M22L initialization calls the existing `LittleBitLinear` decomposition
with binary `STEBinary`, historical Joint-ITQ and 10 iterations. It then
changes only the V forward quantizer to the four-level codebook. The binary
Joint-ITQ basis and the four scale vectors from the existing decomposition are
reused unchanged; no four-level normalization or scale refitting was present.

Selected checkpoint audit:

| Branch | V min / max | V std | V abs p50 / p95 / p99 | V codes `-3,-1,+1,+3` |
|---|---:|---:|---:|---:|
| Mixed gate | -0.1161 / 0.1281 | 0.02678 | 0.02008 / 0.05009 / 0.06392 | 0 / 49.982% / 50.018% / 0 |
| Mixed up | -0.1171 / 0.1150 | 0.02730 | 0.02053 / 0.05094 / 0.06500 | 0 / 50.011% / 49.989% / 0 |

Thus the raw latent values are far inside the outer thresholds and quantize
to the inner binary levels. This is a verified cause of the M22L collapse.
The unchanged binary scale extraction is a verified contributing design
condition; whether it is the dominant cause relative to basis alignment
requires further controlled experiments.

All retained mixed U/V latents were inside their active STE windows. However,
the M22L history did not record per-step latent tensors, gradients, or
updates, and the initial latent tensors were not retained. Exact latent update
magnitudes and level-transition trajectories therefore cannot be recovered
from the accepted artifacts. The observed final occupancy proves no useful
outer-level transition, but does not prove that the learning rate alone
prevented transitions.

## CPU initialization experiments

The following diagnostics used 16 validation activations per branch, one CPU
thread, and no CUDA. They are numerical initialization controls, not
checkpoint-selection evidence.

| Candidate | Gate activation rel. L2 | Up activation rel. L2 | Outer V occupancy |
|---|---:|---:|---:|
| A: collapsed M22L control | 0.4931 | 0.6330 | 0% |
| B: row-normalized V + four-level scale | 0.9780 | 0.9819 | ~22.0% |
| C: product-preserving 45-degree block rotation + mixed codebook | 0.9992 | 0.9994 | ~20.6% |
| D: truncated activation-fitted FP32 factors + four-level scales | 1.1132 | 1.3434 | ~19.0% |

Candidates B–D achieved genuine nonzero outer-code occupancy, but all were
substantially worse than the collapsed control on this bounded activation
diagnostic. Therefore outer-code occupancy alone is not an advancement
criterion.

Candidate B used per-latent-row scale `p95(abs(V))/3`, absorbed into the
existing V-side scale freedom. Candidate C folded the original latent scale
product into V before product-preserving block rotations, then fitted
four-level V scales. Candidate D truncated the retained activation-fitted
rank-3712 FP32 factors to rank 2912 and fitted row scales into the existing
scale-vector slots. No additional stored parameters were introduced.

The CPU experiment also confirmed the raw magnitude problem: row-normalized
M22L V latents had approximately 11% each at `-3` and `+3`, versus zero in
the original candidate. That occupancy did not translate into lower
activation error.

## Advancement decision

No bounded layer-42 GPU candidate was launched. The CPU candidates did not
meet the first milestone of improving the matched binary rank-2912 control,
and their measured activation errors were worse than the collapsed M22L
control. Joint SwiGLU QAT, dense down compensation, and INT4-G32 simulation
remain deferred.

The following remain untested rather than disproven:

- a four-level-specific Joint-ITQ objective optimized against activation
  reconstruction;
- learned per-row four-level scales initialized from an activation loss;
- a carefully matched activation-fitted rank-2912 factorization;
- discrete mixed-codebook basis optimization beyond the bounded block-rotation
  diagnostic.

## Artifacts and retention

- `results/m22m_cpu_initialization.json`
- `results/m22l/representation_audit.json`
- `scripts/m22m_cpu_init_experiments.py`
- `scripts/m22l_representation_audit.py`

The M22L reports, functional metrics, histories, manifests, packed exports,
mixed collapsed checkpoints, and matched binary rank-2912 checkpoints remain
protected. Redundant nonuniform-rank continuous checkpoints are not required
for M22M and are removed only after their histories and exported evidence are
verified.
