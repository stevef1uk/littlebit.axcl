# M22E — Packed substitution and training-state recovery

Date: 2026-12-02

## Phase 1: four-way packed substitution

The four combinations were evaluated with the same layer-04 coding
activations and the original frozen dense down projection. No continuous
pre-binarization factors were required.

| Split | Gate/up | Hidden relative L2 | Hidden cosine | Final MLP relative L2 | MLP cosine |
|---|---|---:|---:|---:|---:|
| validation | V1/V1 | 25.9946% | 0.834076 | 27.8915% | 0.887500 |
| validation | token/V1 | **15.0372%** | 0.834898 | **16.3627%** | 0.888881 |
| validation | V1/token | 26.4692% | 0.836054 | 28.3910% | 0.887484 |
| validation | token/token | 15.5446% | **0.837244** | 16.9395% | 0.888866 |
| test | V1/V1 | 25.6070% | 0.822912 | 27.5897% | 0.881047 |
| test | token/V1 | **15.3473%** | 0.821751 | **16.7652%** | 0.882439 |
| test | V1/token | 26.0417% | 0.824282 | 28.0141% | 0.880555 |
| test | token/token | 15.8161% | 0.824353 | 17.2567% | 0.882296 |

The gate token-normalized checkpoint accounts for nearly all of the
improvement in this independent-projection substitution test. The up
token-normalized checkpoint gives a small cosine change but slightly worsens
the hidden and MLP errors when paired with the token-normalized gate.
These are not joint-optimized SwiGLU results; they isolate branch
substitution effects.

Results:

- `results/packed_substitution_layer_04_validation.json`
- `results/packed_substitution_layer_04_test.json`
- `scripts/packed_gate_up_substitution.py`

## Phase 2: training-state recovery

Faithful continuous factors are retained and do not need to be reconstructed
from packed signs:

- `training/checkpoints/layer_04/gate_proj/{best,final}.pt`
- `training/checkpoints/layer_04/up_proj/{best,final}.pt`
- `training/checkpoints/layer_04/swiglu_joint_v1/{best,final}.pt`

Projection checkpoints contain `latent_parameters` for `U`, `V`, `u1`,
`u2`, `v1`, and `v2`, plus optimizer and training state. The retained joint
checkpoints contain the same latent parameters for both branches and include
optimizer, batch order, RNG state, cursor, configuration and validation
history. The retained joint best checkpoint is step 1600.

The isolated energy-aware trainer now writes separate:

- `best.pt` / `final.pt`: compact deployment exports.
- `best_training.pt` / `final_training.pt`: full training state with
  continuous parameters, optimizer, RNG, batch order, configuration and
  metrics.

This change is in `scripts/energy_loss_training.py`. Existing V1 artifacts
were not modified, and no rerun was required for state recovery.

## Phase 3: intrinsic-difficulty evidence

Existing bounded rank diagnostics remain the applicable evidence. The
randomized CPU spectra captured only the top 64 singular values and are not
an effective-rank proof. For layer 04, the captured squared-energy fractions
were approximately 22.90% for gate and 10.63% for up. This indicates that
the up matrix has a flatter leading spectrum in the sampled range, consistent
with its higher binary-factor difficulty, but does not by itself establish
the rank-3712 approximation limit.

The prior diagnostics also showed that:

- Joint-ITQ materially improves initialization over SVD-only binary factors,
  but leaves a large activation error before QAT.
- V1 projection convergence is strong for gate and much weaker for up.
- Branch errors interact nonlinearly through SwiGLU; independent projection
  metrics are insufficient for rank allocation.
- Activation-weighted measurements are required in addition to weight-space
  spectra.

The existing rank report is:

- `research/m22b_diagnostics/results/rank_suitability.json`

No claim of a native binary arithmetic advantage or of a full-model quality
improvement is made from these diagnostics.
