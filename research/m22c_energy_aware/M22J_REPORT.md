# M22J Layer-42 Initialization Comparisons

## Scope

M22J compared three binary rank-3712 initializations on the recovered layer-42
coding corpus:

- **A — historical:** teacher-weight Joint-ITQ initialization.
- **B — activation-ITQ:** activation-fitted FP32 factors followed by native
  Joint-ITQ and LittleBit scale extraction.
- **C — activation-balance:** product-preserving diagonal scale balancing,
  followed by native Joint-ITQ and scale extraction.

All runs used the existing binary factor representation, rank, optimizer,
training budgets, validation checkpoint policy, and compact checkpoint format.
No inference operation or production artifact was changed.

## Projection QAT

Best validation relative L2 from the independent projection runs:

| Configuration | Gate | Up |
|---|---:|---:|
| A historical | 38.7611% | 51.4139% |
| B activation-ITQ | 40.0074% | 53.0712% |
| C activation-balance | 39.0200% | 51.6153% |

These results do not show an improvement over historical initialization.

## Joint SwiGLU QAT

The final step-2000 validation metrics were:

| Configuration | Gate | Up | SwiGLU | Final MLP |
|---|---:|---:|---:|---:|
| A historical | 40.0526% | 52.0486% | 61.5075% | **60.7407%** |
| B activation-ITQ | 41.1256% | 53.4428% | 62.5640% | 61.9053% |
| C activation-balance | 40.2795% | 52.1068% | 61.8011% | 61.1180% |

Mean validation cosine for the final MLP was 0.7994, 0.7919 and 0.7978 for
A, B and C respectively. Peak recorded VRAM was 4254.5 MiB.

## Down compensation and INT4-G32

Matched 1000-step dense FP32 down compensation was run from each joint
checkpoint. Results below are relative L2:

| Configuration | FP32 validation | FP32 test | INT4 validation | INT4 test |
|---|---:|---:|---:|---:|
| A historical | 59.4610% | **69.1012%** | 59.8829% | **69.3896%** |
| B activation-ITQ | 60.4566% | 70.2580% | 60.8624% | 70.5292% |
| C activation-balance | 59.5994% | 69.3165% | 60.0234% | 69.5959% |

A is better than C on validation and test for both FP32 and INT4-G32 down
projections. INT4 degradation relative to FP32 was 0.4219, 0.4074 and 0.4249
percentage points on validation for A, B and C.

## Controls not executed

The improved oversampled-SVD control was **not** used as an M22J binary
initialization. M22I measured oversampled SVD as a standalone FP32 diagnostic
(`q=3840`, oversampling 128, four power iterations), but all M22J binary
initializations used either the historical teacher-weight path or the
activation-fitted factors followed by native Joint-ITQ.

Configuration C was diagonal scale balancing followed by historical
Joint-ITQ. It was not activation-aware binary basis optimization. No
activation-weighted basis optimization, block rotation, or structured Givens
experiment was executed in M22J.

## Conclusion

Neither activation-fitted initialization followed by historical Joint-ITQ nor
diagonal scale balancing improved layer-42 binary QAT under the matched
conditions. Configuration A remains the strongest of the tested controls,
while B is consistently worse and C is not better on validation or held-out
test data. Activation-aware binary basis optimization remains untested and
deferred; these results do not justify using it as a production change.

## Artifact and cleanup record

Accepted reports, metrics, recovered corpus, activation datasets, selected
checkpoints and M22J histories were retained. Verified redundant final
checkpoints and unselected projection-training final checkpoints were removed:
they duplicated retained best/checkpoint or joint-result evidence. Free disk
space increased from approximately 12 GiB to 22 GiB, preserving the required
15 GiB floor after cleanup. The temporary breach occurred because three joint
checkpoint sets and three down-compensation artifact sets were retained before
intermediate cleanup; the earlier gate checked only starting free space and
did not reserve projected checkpoint/output storage. Future gates must reserve
the 15 GiB floor plus projected peak artifact growth and safety headroom before
launching a run.
