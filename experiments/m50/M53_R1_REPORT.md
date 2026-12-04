# M53-R1 corrected audit report

## Scope

M53-R1 corrects the M53A/M53B audit findings without modifying the original
scripts or results. The corrected scripts are:

- `m53_r1_common.py`
- `m53a_r1_mixed_precision.py`
- `m53b_r1_compensation.py`

The benchmark used Qwen2.5-Coder-14B-Instruct layer 27 first, then layers 4,
6, and 42, with INT3 bulk storage and 40% INT4 G128 groups. No AXModels,
production runtimes, packages, models, or configuration were changed.

## Dataset separation and provenance

Each corrected run uses:

`training/activations/layer_NN/real_coding_v1/test.pt`

with disjoint ranges:

| Split | Range | Tokens |
|---|---:|---:|
| Fit | `[0:1024]` | 1024 |
| Validation | `[1024:2048]` | 1024 |
| Evaluation | `[2048:4096]` | 2048 |

These are disjoint tensor ranges, but they reuse the historical `test.pt`
activation file. The evaluation is therefore not an independent final test;
this limitation is recorded in every JSON result.

## Corrections

- Teacher targets are computed once from the original FP32 checkpoint weights
  and passed explicitly to compensation.
- The prior incorrectly labelled GPTQ-like blockwise regression is absent.
- Every deployable compensated down projection is requantized with the
  original fixed INT3/INT4 group mask. FP32 compensation is reported only as
  an unconstrained diagnostic.
- Nonlinear intermediate-channel scaling is reported unfurled, folded into
  `up_proj`, and folded into `down_proj`; folded variants are requantized.
- Quantization scales are rounded to FP16 before dequantization.
- Validation selection includes the uncompensated mixed baseline and records
  all six regularization trials plus all nonlinear trials.
- Self-tests cover teacher-residual reduction, own-output no-op fitting,
  fixed-mask requantization, storage arithmetic, and split non-overlap.

## Storage accounting

For all four screened layers, the 40% INT4 mixed representation has:

- `96,422,592` bytes total MLP storage (`91.93 MiB`)
- `32,140,864` bytes per projection
- payload, FP16 scales, mask, fixed-mask indices, and 64-byte header included

Matched uniform totals are:

| Representation | Total bytes | MiB |
|---|---:|---:|
| Dense INT4 G128 | 109,486,272 | 104.42 |
| Dense INT3 G128 | 82,944,192 | 79.11 |
| Dense per-output-channel INT4 | 106,234,048 | 101.31 |
| Mixed INT3/INT4, 40% INT4 | 96,422,592 | 91.93 |

Folded scaling adds no storage or runtime multiply. Unfurled scaling adds a
13,824-element FP32 coefficient vector (`55,296` bytes) and one elementwise
multiply per intermediate activation.

## Evaluation results

Relative L2 on the matched evaluation range:

| Layer | Mixed baseline | Selected deployable method | Selected result | Change |
|---:|---:|---|---:|---:|
| 4 | 0.046254 | folded-down nonlinear, requantized | 0.042668 | improved |
| 6 | 0.266285 | folded-up nonlinear, requantized | 0.269623 | regressed |
| 27 | 0.206982 | folded-up nonlinear, requantized | 0.197102 | improved |
| 42 | 0.360645 | folded-down nonlinear, requantized | 0.347204 | improved |

Layer 27 was the gate for extension. Its validation improvement was
`0.219773 -> 0.208589`, and evaluation improvement was
`0.206982 -> 0.197102`. The improvement is meaningful but not sufficient to
claim model-level 14B coding capability, 8K residency, or 8 tokens/sec.

## Resource measurements

The corrected layer runs completed in approximately 2 seconds each. JSON
artifacts record host peak RSS and CUDA allocated/reserved memory for each
run. All final R1 JSON files contain every validation trial, selected result,
storage entries, runtime, and memory telemetry:

- `m53a_r1_layer4_v3.json`, `m53b_r1_layer4_v3.json`
- `m53a_r1_layer6_v3.json`, `m53b_r1_layer6_v3.json`
- `m53a_r1_layer27_v3.json`, `m53b_r1_layer27_v3.json`
- `m53a_r1_layer42_v3.json`, `m53b_r1_layer42_v3.json`

The audit archive also includes the original `m50d_screen.py`.
