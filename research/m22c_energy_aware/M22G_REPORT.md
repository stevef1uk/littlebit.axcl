# M22G — Sensitivity-aware gate QAT

Date: 2026-12-02

## Phase 1 results

The fixed-up gate objectives were run at rank 3712 with the same binary
representation, initialization source, batch ordering, AdamW settings,
learning rate, clipping and 1000-step budget as M22F. A and B are the
accepted M22F controls. C and D were trained in fresh roots:

- C: `results/m22g/gate_C/`
- D: `results/m22g/gate_D/`

| Objective | Gate validation L2 | Weighted gate L2 | Exact hidden substitution L2 |
|---|---:|---:|---:|
| A V1 global control | 3.8332% | 64.045% | 24.841% |
| B token-normalized control | 3.8372% | 59.549% | 13.606% |
| C sensitivity-weighted | 9.5302% at exact-hidden best | 95.658% | **4.1273%** |
| D exact nonlinear hidden | 12.0897% | 183.461% | **4.1142%** |

C selected its weighted objective at step 500, while its best exact nonlinear
hidden validation result was step 900. D selected its exact nonlinear hidden
objective at step 700. The higher standalone gate errors for C/D are expected:
their objectives directly optimize downstream hidden output rather than gate
reconstruction.

The exact nonlinear objectives were numerically stabilized by normalizing
against teacher hidden energy with a `1e-12` clamp. Sensitivity weighting uses
teacher up squared and the squared SiLU derivative.

## Joint SwiGLU and down compensation

The same historical joint objective, 2000-step budget and dense down
compensation were applied to C and D. A/B are the M22F controls.

| Config | Initial joint hidden | Best joint MLP | FP32 down validation | INT4-G32 validation |
|---|---:|---:|---:|---:|
| A V1/V1 | 25.9946% | 4.6707% | 4.5311% | 5.7995% |
| B token/V1 | 15.0372% | 4.2946% | 4.2099% | 5.5152% |
| C sensitivity/V1 | **5.6337%** | **4.2090%** | 4.1599% | 5.4870% |
| D nonlinear/V1 | **5.2918%** | **4.0685%** | **3.9587%** | **5.3605%** |

C and D start joint training with much lower hidden error than A/B because
their gate checkpoints directly optimize the fixed-up SwiGLU output. D is the
best M22G result after joint training, FP32 down compensation and simulated
INT4-G32 deployment. Its INT4 validation error improves on M22F B by about
2.8%.

Test results were kept separate from selection:

| Config | FP32 down test L2 | INT4-G32 test L2 |
|---|---:|---:|
| C | 3.3668% | 4.8790% |
| D | 3.1913% | 4.7796% |

## Phase 2 — difficult-layer activation regeneration

Layer 06 and layer 42 retain:

- complete `corpus_manifest.json`;
- train, validation and test split manifests;
- retained test tensors;
- original extraction settings in the manifest and summary metadata.

Their train and validation tensors were deleted. An isolated regeneration
script was prepared at `scripts/regenerate_layer_activations.py`. It
successfully loaded the layer-06 teacher prefix to approximately 4.77 GiB
GPU allocation, but regeneration stopped before writing tensors because the
manifest source paths point to deleted Docker paths such as
`/usr/local/lib/python3.12/lib2to3/fixes/fix_nonzero.py`. The corresponding
raw corpus files are not retained in the current OMEN workspace, and no
replacement was guessed. The original layer-06 and layer-42 activation
directories were not modified.

Exact regeneration therefore remains blocked on recovering the raw corpus
files or an authoritative remapped corpus archive. Estimated regenerated
storage is approximately 720 MiB per layer (640 MiB train plus 80 MiB
validation), with roughly 5 GiB peak GPU memory for layer 06 and more for
layer 42 using the current extractor. No difficult-layer training was
started.

## Phase 3 — provenance and independent evaluation preparation

All C/D gate, joint and down artifacts preserve separate compact and
continuous training states. Objective definitions and checkpoint-selection
metrics are recorded in each `history.json`; no V1 artifact was overwritten.

A fresh independent coding corpus is not yet executed because the retained
raw corpus paths required for exact activation extraction are unavailable.
The existing teacher-forcing corpus can seed a future independent corpus, but
it must be materialized with new source identifiers and hashes before use.

## Artifacts

- `scripts/m22g_gate_training.py`
- `scripts/m22f_down_compensation.py`
- `scripts/regenerate_layer_activations.py`
- `results/m22g/gate_C/`
- `results/m22g/gate_D/`
- `results/m22g/joint/C/`
- `results/m22g/joint/D/`
- `results/m22g/down/C/`
- `results/m22g/down/D/`

No architecture, rank, deployed representation, original V1 asset or
production runtime was changed.
