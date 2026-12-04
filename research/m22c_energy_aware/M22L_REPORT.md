# M22L — Initial Binary-U / 2-bit-V Layer-42 Screening

## Status

Initial independent projection screening is complete. The candidate uses
binary `U`, symmetric four-level 2-bit `V`, rank 2912, the existing four
FP32 scale vectors, and the existing LittleBit factor arithmetic. No
production V1 artifact, runtime, NPU service, Raspberry Pi service, or
HumanEval process was modified.

The Raspberry Pi was not required. Ollama was stopped by the user before the
GPU runs; both experiments used the existing `littlebit-pulsar2-gpu`
container and the RTX 4070 SUPER.

## Configuration and numerical integrity

| Item | Measured configuration |
|---|---|
| Layer | 42 |
| Projections | Gate and up, independently |
| Rank | 2912 |
| `U` representation | Binary, 32-bit LSB-first packed words |
| `V` representation | 2-bit symbols, four per byte, LSB-first |
| Codebook | `{-3, -1, +1, +3}` |
| Padding symbol | Code 3 (`+3`) |
| Scales | Four FP32 vectors, unchanged shapes and convention |
| QAT surrogate | Identity gradient for `-3 < latent < 3`, zero outside |
| Steps / batch / LR | 1000 / 64 / 1e-4 |
| Selection | Validation only; test was evaluated afterward |

The exhaustive 256-byte packing test passed for both branches. Serialized
round-trips passed for binary `U`, 2-bit `V`, all scales, and the independent
decoded forward path.

The raw factor-branch payload is exactly **8,858,368 bytes**:

| Component | Bytes |
|---|---:|
| Binary `U` | 5,031,936 |
| 2-bit `V` | 3,727,360 |
| Four FP32 scales | 99,072 |
| **Total** | **8,858,368** |

Each `weights.npz` is 8,859,840 bytes. Combining two such branches with the
standard 39,813,120-byte dense INT4-G32 down projection gives the planned
57,529,856-byte raw MLP payload, below the 57,604,096-byte V1 budget. The
NPZ and sidecar files are archive metadata, not payload bytes.

Decoded-forward relative L2 error against the in-memory quantized model was
`3.31e-7` for gate and `4.58e-7` for up; mean cosine was 1.0 within float
rounding.

## Projection results

| Projection | Candidate validation rel. L2 | Historical validation rel. L2 | Difference | Candidate test rel. L2 |
|---|---:|---:|---:|---:|
| Gate | 0.417576 (41.76%) | 0.387611 (38.76%) | +0.029965 / +7.73% | 0.472083 (47.21%) |
| Up | 0.554049 (55.40%) | 0.514139 (51.41%) | +0.039911 / +7.76% | 0.618610 (61.86%) |

Candidate best validation checkpoints were gate step 600 and up step 500.
The historical controls also selected step 500. The candidate therefore does
not demonstrate a standalone projection improvement over the historical
binary rank-3712 control.

Candidate cosine and token-error metrics:

| Projection / split | Mean cosine | P50 token error | P95 token error | P99 token error |
|---|---:|---:|---:|---:|
| Gate validation | 0.906546 | 0.416684 | 0.502987 | 0.546103 |
| Gate test | 0.881479 | 0.476319 | 0.550575 | 0.573879 |
| Up validation | 0.828522 | 0.565172 | 0.627430 | 0.671985 |
| Up test | 0.788471 | 0.612651 | 0.678578 | 0.699686 |

The test split was not used for checkpoint selection. Historical control
histories retain validation metrics but do not contain directly comparable
test metrics.

## Runtime and memory

| Projection | Elapsed time | Peak CUDA allocation | Checkpoint size | Directory size |
|---|---:|---:|---:|---:|
| Gate | 38.37 s | 2,908,179,968 bytes | 220,761,412 bytes | ~220 MiB |
| Up | 38.29 s | 2,908,179,968 bytes | 220,761,412 bytes | ~220 MiB |

The two retained directories occupy approximately 439 MiB. Root filesystem
availability remained approximately 89 GiB after both runs. Post-run GPU
memory was approximately 58 MiB used and 11.8 GiB free; host available
memory was approximately 27 GiB.

## Functional cross-substitution

The four requested substitutions were evaluated on the layer-42 validation
split with the dense teacher down projection frozen. No joint QAT or down
compensation was performed.

| Case | Gate / up | SwiGLU hidden rel. L2 | Frozen-down MLP rel. L2 | Hidden cosine | MLP cosine |
|---|---|---:|---:|---:|---:|
| A | Historical / historical | 0.673628 | 0.666413 | 0.736056 | 0.747557 |
| B | Mixed / historical | 0.700429 | 0.693629 | 0.707861 | 0.720175 |
| C | Historical / mixed | 0.699147 | 0.691124 | 0.707266 | 0.721268 |
| D | Mixed / mixed | 0.722648 | 0.714758 | 0.680809 | 0.695558 |

The mixed representation is worse than the historical control in all four
functional metrics. This conclusion is based on functional validation as
requested, not independent projection metrics alone.

## Rank reduction and precision isolation

Matched historical-ITQ binary controls were trained for 1000 steps at rank
2912. The mixed rank-2912 values are included for direct comparison.

| Projection | Binary r3712 validation | Binary r2912 validation | Binary/2-bit r2912 validation | Binary r2912 test | Binary/2-bit r2912 test |
|---|---:|---:|---:|---:|---:|
| Gate | 0.387611 | 0.417322 | 0.417576 | 0.471027 | 0.472083 |
| Up | 0.514139 | 0.554469 | 0.554049 | 0.617980 | 0.618610 |

At rank 2912, the extra nominal V precision provides no measurable benefit:
the binary and mixed validation results differ by 0.000254 for gate and
0.000420 for up, with mixed test error slightly worse for both branches.
The dominant degradation is rank reduction from 3712 to 2912.

## Nonuniform binary rank allocation

The two storage-equivalent allocations were trained and evaluated
independently:

| Allocation | Gate validation / test | Up validation / test | Hidden rel. L2 | Frozen-down MLP rel. L2 |
|---|---:|---:|---:|---:|
| Gate 3328 / up 4096 | 0.401215 / 0.452786 | 0.497145 / 0.555878 | 0.676854 | 0.669651 |
| Gate 4096 / up 3328 | 0.374652 / 0.424540 | 0.532311 / 0.594373 | 0.675634 | 0.667639 |
| Historical 3712 / 3712 | 0.387611 / unavailable | 0.514139 / unavailable | 0.673628 | 0.666413 |

Both allocations exactly meet the raw V1 payload:

```text
gate3328/up4096 = 7,983,104 + 9,807,872 + 39,813,120
                = 57,604,096 bytes
gate4096/up3328 = 9,807,872 + 7,983,104 + 39,813,120
                = 57,604,096 bytes
```

The gate-3328/up-4096 allocation improves the up projection relative to
rank-3328 and is the better directional allocation for the asymmetric
branches, but neither allocation improves the historical functional control.
The gate-4096/up-3328 allocation has the lower functional error of the two
nonuniform cases, but remains worse than historical control.

## Initialization, occupancy and convergence audit

All rank controls used historical Joint-ITQ initialization with 10 iterations,
AdamW at `1e-4`, batch 64, and validation-only selection at 50-step intervals.
The mixed run used the same initialization procedure and optimizer budget.
Best steps were 500 for binary rank controls, 600 for mixed gate, and 500 for
mixed up.

The mixed V latent distributions never selected the outer codebook values:
both gate and up had code fractions `0.0, ~0.5, ~0.5, 0.0` for
`{-3,-1,+1,+3}`. Thus the nominal 2-bit V factors were effectively binary.
All mixed U and V latent values were inside their active STE windows
(`-1<x<1` for U and `-3<x<3` for V), with active fraction 1.0 in the
retained checkpoints. Historical binary factors also had active fraction 1.0.
Scale magnitudes remained finite and branch-specific; no scale-only pathology
was observed.

| Run type | Elapsed per branch | Peak CUDA allocation | Raw branch payload |
|---|---:|---:|---:|
| Binary rank 2912 | 21.3 s | 3831.8 MiB | 6,994,688 bytes |
| Binary rank 3328 | 24.1 s | 3996.5 MiB | 7,983,104 bytes |
| Binary rank 4096 | 29.2 s | 4295.5 MiB | 9,807,872 bytes |
| Binary/2-bit rank 2912 | 38.3 s | 2773.5 MiB | 8,858,368 bytes |

## Updated decision

The requested functional gate is complete. Binary-U/2-bit-V rank 2912 is
negative both independently and functionally; its V codebook collapsed to
the inner binary levels. Binary rank reduction to 2912 explains the quality
loss, while nonuniform rank allocation does not recover the historical
functional result at the same payload.

No joint QAT, dense down compensation, INT4-G32 simulation, production
modification, physical NPU work, full-model retraining, or HumanEval work was
launched. Improved-SVD initialization, genuinely activation-aware binary
basis optimization, residual representations, and other candidate matrices
remain untested alternatives rather than disproven methods.

## Artifacts

- `results/m22l/layer_42_binary_u_2bit_v_gate/`
- `results/m22l/layer_42_binary_u_2bit_v_up/`
- `results/m22l/layer_42_binary_rank2912_gate/`
- `results/m22l/layer_42_binary_rank2912_up/`
- `results/m22l/layer_42_binary_rank3328_gate/`
- `results/m22l/layer_42_binary_rank3328_up/`
- `results/m22l/layer_42_binary_rank4096_gate/`
- `results/m22l/layer_42_binary_rank4096_up/`
- `results/m22l/functional_substitution_validation_v2.json`
- `results/m22l/representation_audit.json`
- `scripts/m22l_projection_screen.py`
- `scripts/m22l_functional_substitution.py`
- `scripts/m22l_binary_rank_screen.py`
- `scripts/m22l_representation_audit.py`

