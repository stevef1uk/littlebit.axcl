# M23 Hybrid Pareto Results

## Metric audit

The evaluator's stored results are internally consistent. Original BF16 is
the teacher reference, so its top-1 agreement is exactly `1.0000`. The
previous final-layer report incorrectly displayed `0.9488` for BF16; that
number belongs to the full dense INT4 candidate. The evaluator was not
defective, and the measured candidate results were not changed.

The full dense INT4 comparison recovered `97.90%` of the V1 NLL deficit.
The six-layer INT4 candidate recovered `49.41%` of that same V1 deficit. Its
`99.2%` figure is a different comparison: retention of the equivalent
six-layer BF16 restoration benefit.

## Recovered-corpus Pareto screen

All results use the 32-sequence M22H-recovered teacher-forcing corpus and
fresh subprocesses for each model load.

| Configuration | INT4 layers | Target NLL | NLL degradation | V1 deficit recovered | KL | Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| LittleBit V1 | 0 | 2.095555 | 0.715633 | 0.00% | 0.748596 | 0.7146 |
| INT4 42--47 | 6 | 1.741928 | 0.362006 | 49.41% | 0.427752 | 0.7740 |
| INT4 36--47 | 12 | 1.662410 | 0.282488 | 60.53% | 0.335608 | 0.8027 |
| INT4 12--23 + 36--47 | 24 | 1.538702 | 0.158780 | 77.81% | 0.193938 | 0.8505 |
| INT4 12--47 | 36 | 1.432342 | 0.052420 | 92.68% | 0.068823 | 0.9144 |
| Dense INT4 all 48 | 48 | 1.394926 | 0.015004 | 97.90% | 0.022831 | 0.9488 |

The 24-layer candidate remains viable despite missing the provisional 90%
screening target. It clears the 75% “promising” threshold and should not be
rejected without functional coding-task results.

## Storage accounting

The 47 standardized LittleBit archives occupy `2,707,726,338` bytes.
Legacy layer zero is used by the software V1 model and consists of:

- `models/real_qat_v1/gate_proj_14b_packed.npz`: 8,897,474 bytes
- `models/up_qat_v1/up_proj_14b_packed.npz`: 8,897,474 bytes
- `training/checkpoints/down_proj_14b_dense_compensating_best.pt`:
  1,132,734,914 bytes

Thus legacy layer zero contributes `1,150,529,862` bytes. The following
like-for-like MLP artifact totals include it for selective hybrids; the
full dense INT4 reference uses its layer-zero INT4 export instead.

| Configuration | Selective MLP bytes | Including legacy layer zero |
|---|---:|---:|
| INT4 42--47 | 3,078,711,554 | 4,229,241,416 |
| INT4 36--47 | 3,449,696,767 | 4,600,226,629 |
| INT4 12--23 + 36--47 | 4,191,667,190 | 5,342,197,052 |
| INT4 12--47 | 4,933,637,604 | 6,084,167,466 |
| Dense INT4 all 48 | 5,733,219,230 | 5,733,219,230 |

These are serialized research-artifact sizes, not complete resident
deployment memory. Attention, embeddings, output head, runtime buffers,
expanded weights, and KV cache are excluded.

## Resource measurements

Peak values from the isolated screen:

| Configuration | Peak RSS | Peak allocated VRAM |
|---|---:|---:|
| INT4 36--47 | 7,457 MiB | 9,469 MiB |
| INT4 12--23 + 36--47 | 8,164 MiB | 9,469 MiB |
| INT4 12--47 | 8,873 MiB | 9,469 MiB |

## Decision and next step

The Pareto sweep is complete. No 36-layer-plus configurations will be
launched. The 24-layer candidate is retained for functional testing because
its quality/storage tradeoff is credible; the 36-layer candidate is the
quality-leading selective hybrid and exceeds 90% NLL recovery. The six-layer
candidate remains the smallest selective candidate.

The next evaluation should compare the 6-, 24-, 36-layer hybrids, LittleBit
V1, and full dense INT4 on a small independent set of actual coding tasks,
then measure complete model deployment memory rather than relying on archive
size.
