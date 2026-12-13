# Conventional 7B N-gram Speculative-Decoding Acceptance

Date: 2026-12-02

## Method

Three greedy coding traces were evaluated retrospectively: the accepted
17-token `add_numbers` trace, the 80-token task-manager trace, and a newly
collected 80-token CSV-parser trace. The machine-readable result is
`benchmarks/qwen7b_ngram_speculative_results.json`.

For n-gram sizes 2–5 and candidate limits 3, 7 and 15, each predictor was
built only from prompt tokens and already committed output tokens. Draft
tokens were never added to the predictor before target verification. A cycle
emits all consecutive matches, plus one target correction token on the first
mismatch.

## Aggregate results

The strongest aggregate result was n=2 with a 7- or 15-token candidate
limit:

- 177 target tokens, 150 verification cycles
- 51.3% of cycles produced a draft
- 27 accepted candidate tokens, **15.25% accepted-token coverage**
- **1.180 emitted tokens/cycle**
- 118.0 ms maximum verification-cycle budget for 10 tok/s
- 147.5 ms maximum verification-cycle budget for 8 tok/s

Increasing the candidate limit above 7 did not improve acceptance. Aggregate
accepted-token coverage by n-gram size was approximately:

| N-gram | Accepted coverage | Best mean emitted/cycle |
|---:|---:|---:|
| 2 | 15.25% | 1.180 |
| 3 | 7.91% | 1.086 |
| 4 | 3.39% | 1.035 |
| 5 | 0.56% | 1.006 |

## Per-prompt result for n=2, candidate limit 7

| Trace | Output tokens | Accepted coverage | Accepted/cycle | Emitted/cycle | 10 tok/s cycle budget |
|---|---:|---:|---:|---:|---:|
| `add_numbers` | 17 | 23.53% | 0.308 | 1.308 | 130.8 ms |
| Task manager | 80 | 11.25% | 0.127 | 1.127 | 112.7 ms |
| CSV parser | 80 | 17.50% | 0.212 | 1.212 | 121.2 ms |

The complete n-by-candidate matrix, cycle details and trace lengths are in
the evidence JSON.

## Acceptance decision

This bounded result does **not** justify developing multi-token NPU
verification graphs yet. Host n-gram drafting adds only about 0.18 emitted
tokens per verification cycle in the aggregate best case, with low
accepted-token coverage and no improvement from candidate limits above 7.

For comparison, the existing single-token decode is about 268.8 ms/token.
To reach 10 tok/s, a speculative cycle would need to complete within about
118 ms at the observed 1.18 emitted tokens/cycle. That requires a major
verification speedup while acceptance remains modest; the present traces do
not establish a credible path. The result is a screening measurement, not a
claim about all prompts or more advanced learned draft models.
