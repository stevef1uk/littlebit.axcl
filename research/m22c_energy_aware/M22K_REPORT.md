# M22K Layer-42 Binary Optimization Diagnostic

## Scope and optimizer state

M22K compared three layer-42 projection-training modes for both gate and up:

- **Historical:** simultaneous STE optimization of U, V, and all four scales.
- **Alternating:** 100-step phases alternating U and V, with all scales
  trainable in both phases.
- **Scale-only:** U and V frozen, with only `u1`, `u2`, `v1`, and `v2`
  trainable.

All six arms started from the same accepted M22J historical projection-best
checkpoint for their projection. The original optimizer state was not retained;
every arm used a newly reset AdamW optimizer with the same learning rate,
batch order, 1000-step budget, batch size and gradient clipping rule. No
accepted checkpoint was overwritten.

## Forward and encoding integrity

Every arm used `LittleBitLinear._compute_forward` with `STEBinary`, the native
four-vector scale parameterization, and `_binarized=False`. Initial and final
U/V factors were converted to signed int8, packed with the repository's
LSB-first `binary_packer`, unpacked with `binary_unpacker`, and compared
bit-exactly. Every recorded initial and final factor check passed. No
alternate FP32 latent forward was used.

## Projection validation results

Relative L2 on validation data:

| Projection | Mode | Best step | Best | Final | Time |
|---|---|---:|---:|---:|---:|
| Gate | Historical | 100 | 38.9943% | 39.7537% | 45.1 s |
| Gate | Alternating | 300 | **38.3496%** | 38.8471% | 33.2 s |
| Gate | Scale-only | 200 | 38.5519% | 38.5526% | 21.5 s |
| Up | Historical | 200 | 51.7529% | 52.8702% | 45.2 s |
| Up | Alternating | 300 | **50.8561%** | 51.8399% | 33.4 s |
| Up | Scale-only | 700 | 51.3479% | 51.3512% | 22.1 s |

The accepted M22J historical projection-best references were 38.7611% gate
and 51.4139% up. Alternating improved those references by 1.06% and 1.08%
relative, respectively. Scale-only improved gate by 0.54% but up by only
0.13%; it was not selected.

## Sign, gradient and scale telemetry

Telemetry was recorded every step for sign changes and every tenth step for
distribution summaries. Mean per-step sign-flip fractions were:

| Mode | Gate U | Gate V | Up U | Up V |
|---|---:|---:|---:|---:|
| Historical | 0.4285% | 0.2320% | 0.4513% | 0.2668% |
| Alternating | 0.1922% | 0.0968% | 0.2045% | 0.1130% |
| Scale-only | 0% | 0% | 0% | 0% |

No optimizer step exceeded the norm-1 clipping threshold. Mean absolute
factor-gradient magnitudes were approximately `5e-8` for U and `1e-7` for V,
while scale-gradient magnitudes were approximately `5e-5` to `9e-5`.
Scales therefore received substantially larger continuous gradients than the
latent factors. Scale values continued changing in all arms; at the final
step, typical mean absolute scale changes were approximately `1.5e-5` to
`2.8e-5` per step. The audit supports ongoing scale adaptation but does not
show that scales alone recover the lost factor quality.

Alternating reduced sign activity and reached its best validation point at
step 300 in both branches. Historical and scale-only arms showed later
regression or saturation. These observations are optimization behavior under
the tested reset and schedule, not evidence of a fundamental binary limit.

## Joint and down evaluation of the selected candidate

Alternating was the only mode with an approximately 1% improvement in both
projections, so it alone advanced to joint QAT. Its best joint validation
checkpoint was step 1500:

| Metric | Historical M22J A | M22K alternating |
|---|---:|---:|
| Gate | 40.0526% | 39.8940% |
| Up | 52.0486% | 51.7659% |
| SwiGLU | 61.5075% | 61.3849% |
| Final MLP | 60.7407% | **60.6885%** |

The joint final-MLP improvement was only 0.086% relative. Because the
projection-stage improvement cleared the advancement gate, matched dense down
compensation and INT4-G32 simulation were completed:

| Down representation | Validation | Test |
|---|---:|---:|
| FP32 compensated down | 59.4236% | 69.1156% |
| INT4-G32 compensated down | 59.8539% | 69.4089% |

Historical M22J A was 59.4610% / 69.1012% for FP32 and 59.8829% / 69.3896%
for INT4 validation/test. Alternating is marginally better on validation but
does not improve held-out test error. It is not a production replacement.

The joint run measured 4254.5 MiB peak VRAM. Projection peak VRAM was not
captured by the first telemetry implementation; projection wall time and all
optimization telemetry were captured.

## Resource accounting

Free disk was 22 GiB before M22K outputs. The six selected projection
checkpoints, joint checkpoint and down artifacts reduced it to 18 GiB before
cleanup, remaining above the 15 GiB floor. Unselected final checkpoints were
then removed, leaving 19 GiB free. The run used one GPU process at a time and
did not modify deployed artifacts or the recovered corpus.

Future runs must reserve the 15 GiB floor plus projected checkpoint/output
growth and safety headroom before launch, as specified in
`M22K_EXECUTION_PLAN.md`.

## Conclusion

Alternating U/V optimization measurably reduced projection validation error
under a reset optimizer, with lower sign-flip rates and lower wall time than
simultaneous continuation. The improvement largely disappeared after joint
SwiGLU optimization and did not survive held-out down-compensation test
evaluation. Scale-only optimization was insufficient. No evidence currently
justifies discrete sign search, a production change, or a broader layer
replication.
