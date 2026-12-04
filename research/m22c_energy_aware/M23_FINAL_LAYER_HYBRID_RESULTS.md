# M23 Final-Layer INT4 Hybrid Results

## Summary

The final screen used 32 teacher-forced coding sequences built from the
authoritative M22H-recovered source tree. It compared the fully compressed
LittleBit V1 model, the earlier seven-layer INT4 candidate, BF16 and INT4
restoration of layers 42--47, and a conventional dense INT4-G32 MLP reference.
Each row was evaluated in a fresh subprocess because retaining successive
14B model instances in one process exhausted the CUDA allocator.

The six-layer INT4 candidate is the leading selective hybrid, but its result
is materially below the full dense INT4 reference. It recovers 49.41% of the
V1 NLL deficit recovered by restoring all MLPs to dense INT4, while using
dense INT4 only in layers 42--47.

## Recovered-corpus results

| Configuration | Target NLL | NLL degradation | NLL deficit recovered | KL | Top-1 agreement |
|---|---:|---:|---:|---:|---:|
| Original BF16 | 1.379922 | 0.000000 | 100.00% | 0.000000 | 1.0000 |
| LittleBit V1 | 2.095555 | 0.715633 | 0.00% | 0.748596 | 0.7146 |
| Dense INT4 layers 38--44 | 1.932062 | 0.552140 | 22.85% | 0.569016 | 0.7479 |
| BF16 layers 42--47 | 1.738969 | 0.359047 | 49.83% | 0.424294 | 0.7773 |
| INT4 layers 42--47 | 1.741928 | 0.362006 | 49.41% | 0.427752 | 0.7740 |
| Dense INT4 all 48 MLPs | 1.394926 | 0.015004 | 97.90% | 0.022831 | 0.9488 |

The layers 42--47 INT4 candidate retains 99.2% of the BF16 42--47
restoration's measured NLL benefit (0.353627 versus 0.356586 absolute
recovery). The seven-layer layers 38--44 candidate is weaker on this
recovered corpus than the final-layer candidate.

## Storage

The dense INT4-G32 export uses signed codes in `[-7, 7]`, FP16 group scales,
32-value groups, and independently verified packed round trips.

| Representation | MLP artifact storage |
|---|---:|
| LittleBit V1 layers 1--47 | 2,707,726,338 bytes |
| Dense INT4 layers 42--47 | 716,652,396 bytes |
| Six-layer INT4 hybrid MLP artifacts | 3,078,711,554 bytes |
| Dense INT4 all 48 MLPs | 5,733,219,230 bytes |

The hybrid total excludes unchanged attention, embeddings, norms, tokenizer,
and output-head assets. It is an artifact-size comparison, not a resident
memory or deployment-capacity claim. The six restored INT4 layers each have
119,442,066--119,442,068 bytes including the archive metadata. The
LittleBit totals include layers 1--47 only; legacy layer zero is accounted
separately in the Pareto report because it uses two packed factor archives
and a dense FP32 compensating-down checkpoint.

## Resources and method

Peak per-configuration measurements from the fresh-process screen were:

| Configuration | Peak RSS | Peak allocated VRAM |
|---|---:|---:|
| LittleBit V1 | 6,747 MiB | 9,469 MiB |
| Dense INT4 38--44 | 7,165 MiB | 9,469 MiB |
| BF16 42--47 | 11,992 MiB | 9,469 MiB |
| INT4 42--47 | 7,104 MiB | 9,469 MiB |
| Dense INT4 all | 9,583 MiB | 8,734 MiB |

The original BF16 top-1 value is exactly 1.0000 because it is the teacher
reference. The earlier 0.9488 in this table was a report transcription error;
0.9488 belongs to the full dense INT4 candidate. The evaluator's stored JSON
is correct. The teacher-forced metrics use continuation tokens only and
identical token IDs. No HumanEval tasks were used for layer selection. The recovered corpus
provenance is recorded in
`results/teacher_forcing_corpus_m23_32.json`; raw generations and production
V1 assets were unchanged.

## Decision

Designate dense INT4 restoration of layers 42--47 as the leading selective
hybrid candidate. It is substantially smaller than a full dense INT4 model
and retains nearly all of the measured benefit of BF16 restoration for those
layers. However, it recovers only about half of the LittleBit V1 NLL deficit
on the recovered 32-sequence corpus. The full dense INT4 reference establishes
that the remaining degradation is distributed beyond layers 42--47.

Do not claim that the six-layer candidate is a final minimum-viable model
without a separate functional coding evaluation and deployment-memory
accounting. A twelve-layer restoration should be considered only if the
current quality target requires further recovery.
