# M22F — Faithful joint SwiGLU and dense down compensation

Date: 2026-12-02

## Summary

All four configurations were rerun with rank 3712, identical initialization
and optimizer settings, the historical V1 joint loss, validation checkpoint
selection and fresh output roots. Continuous factors were retained in
`best_training.pt` and `final_training.pt`; compact exports remained
separate.

The gate effect survives faithful joint optimization and dense compensation.
Configuration D is best on validation after joint training, while B is best
after FP32 down compensation. The primary result is that the independent
approximately 40% gate-driven improvement remains material after nonlinear
joint optimization, but dense compensation narrows the final differences.

## Joint SwiGLU validation

The initial row is before joint training. Best hidden is selected by the
historical SwiGLU validation relative L2; best MLP is reported separately.

| Config | Initial hidden | Initial MLP | Best hidden step/error | MLP at hidden-best | Best MLP step/error |
|---|---:|---:|---:|---:|---:|
| A V1/V1 | 25.9946% | 27.8915% | 1600 / 5.1388% | 4.6707% | 1200 / 4.6430% |
| B token/V1 | **15.0372%** | **16.3627%** | 1500 / **4.9123%** | **4.3361%** | 1600 / **4.2946%** |
| C V1/token | 26.4692% | 28.3910% | 1600 / 5.1231% | 4.7088% | 1200 / 4.6450% |
| D token/token | **15.5446%** | **16.9395%** | 1600 / **4.9043%** | **4.2783%** | 1600 / **4.2783%** |

Configuration A reproduces the retained historical joint result: the
historical best was step 1600 with approximately 5.14% SwiGLU error and
4.67% MLP error.

## Dense down compensation

Each down projection used the same dense FP32 methodology: teacher down
initialization, AdamW, zero weight decay, learning rate `1e-4`, batch 64,
gradient clipping 1.0, 1000 steps and global normalized MSE. The target was
the original teacher MLP output and validation selected the FP32 checkpoint.
The compact gate/up forward was used to generate student hidden states.

### Validation

| Config | FP32 down L2 | FP32 cosine | INT4-G32 down L2 | INT4 cosine |
|---|---:|---:|---:|---:|
| A | 4.5311% | 0.965667 | 5.7995% | 0.962935 |
| B | **4.2099%** | **0.965983** | **5.5152%** | **0.963246** |
| C | 4.4766% | 0.965602 | 5.7548% | 0.962837 |
| D | 4.2256% | 0.965421 | 5.5833% | 0.962687 |

Configuration A is within approximately 0.06 percentage points of the
retained historical compensated V1 validation result before INT4
down-projection quantization. INT4-G32 adds approximately 1.27 percentage
points for A. B remains best by FP32 and INT4 validation L2.

### Test

| Config | FP32 down L2 | FP32 cosine | INT4-G32 down L2 | INT4 cosine |
|---|---:|---:|---:|---:|
| A | 3.6748% | 0.961465 | 5.1335% | 0.958835 |
| B | 3.8281% | 0.961256 | 5.2013% | 0.958646 |
| C | 3.9539% | 0.961267 | 5.3328% | 0.958616 |
| D | 3.8423% | 0.961045 | 5.2716% | 0.958403 |

Test values were not used for checkpoint selection. They are reported
separately from validation, and should be interpreted alongside the
previously inspected M22E test results.

## Why token-normalized gate training matters

Independent packed diagnostics show that standalone gate global L2 hides the
downstream effect:

| Config | Gate global L2 | Gate error weighted by up | SiLU-derivative/up weighted | Exact gate substitution |
|---|---:|---:|---:|---:|
| A/C V1 gate | 3.83% | 64.05% validation | 24.96% | 24.84% |
| B/D token gate | 3.84% | **59.55%** validation | **13.82%** | **13.61%** |

The same pattern holds on test: exact gate substitution falls from 24.14% to
13.66%. The gate error correlation with up error is near zero, so the result
is not explained by simple error anticorrelation. The dominant mechanism is
the gate error after multiplication by the teacher up activation and the
SiLU derivative. Token normalization changes the distribution of gate errors
in a way that is much more favorable to the nonlinear SwiGLU output despite
nearly unchanged aggregate gate L2.

The interaction term between gate and up errors is small but nonzero
(approximately 1.2–1.4% hidden relative L2). The combined error is therefore
primarily gate substitution error plus the independent up contribution, not
large cancellation between branches.

## Storage and resource use

Measured M22F result storage:

- Projection full-state roots: **9.7 GiB**
- Joint checkpoints and evaluations: **13 GiB**
- Down compensation and exports: **3.2 GiB**
- Total M22F artifacts: approximately **26 GiB**

Joint training peak allocated VRAM was approximately **4.25 GiB**. The four
projection jobs each took approximately 27 seconds. Joint and down scripts
did not persist wall-clock duration in their JSON schemas; all runs used
2000 and 1000 steps respectively and completed without resource errors.

## Artifacts

- `results/m22f/projections/`
- `results/m22f/joint/`
- `results/m22f/down/`
- `results/m22f_gate_weighted_diagnostics.json`
- `scripts/m22f_down_compensation.py`
- `scripts/m22f_gate_weighted_diagnostics.py`
- `scripts/train_swiglu_joint_ab.py`

No original V1 checkpoints, compact models, HumanEval artifacts or production
runtimes were modified.
