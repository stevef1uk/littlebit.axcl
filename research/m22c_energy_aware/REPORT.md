# M22C — Energy-aware compression investigation

Status: preparation and bounded evidence review complete. No training or new
GPU workload was launched.

## A. Metric-definition audit

**CONFIRMED.** `research/m22b_diagnostics/scripts/activation_error_analysis.py`
computes, for each token, `hidden_t.square().sum(1)` and ranks the 4,096
tokens by that SwiGLU hidden-output energy. Therefore
`teacher_energy_top_1pct_fraction` means the fraction of total **hidden
output squared energy** in the highest-energy 1% of tokens, not channels,
elements, input activations, or final MLP outputs.

Its `error_excluding_high_energy` values are the **mean per-token relative
L2** after removing the highest-energy tokens. They are not an aggregate
relative L2. The independent audit instead accumulates final MLP squared error
and final MLP teacher energy, then reports
`sqrt(sum(error^2) / sum(teacher^2))`; its cosine is for the final MLP output.
The activation diagnostic cosine is for the pre-down-projection SwiGLU hidden
output. Both use the same packed V1 projection arithmetic and the same teacher
gate/up weights, but they measure different tensors.

The reported discrepancy is therefore expected:

| layer | aggregate final MLP L2 | mean token hidden L2 | hidden mean cosine |
|---:|---:|---:|---:|
| 4 | 5.2519% | 37.9392% | 0.92566 |
| 5 | 5.8125% | 42.7382% | 0.90637 |
| 6 | 46.8082% | 48.5487% | 0.87690 |
| 27 | 38.5475% | 62.3119% | 0.78079 |
| 42 | 69.4516% | 67.1899% | 0.73246 |
| 47 | 35.2746% | 42.5763% | 0.89731 |

These are not interchangeable metrics. M22B did not retain per-token
teacher/final-MLP tensors, so exact aggregate final-MLP error after excluding
high-energy tokens cannot be reconstructed from the JSON outputs alone.
`scripts/metric_audit.py` is prepared to calculate that quantity from a fresh,
bounded rerun.

**SUPPORTED HYPOTHESIS.** Layers 4 and 5 have favorable aggregate error partly
because a small number of high-energy hidden-output tokens dominate the global
energy denominator. This is not the whole explanation: removing the top 1% or
5% by hidden energy changes their mean token error by less than 0.5 percentage
points. The high-energy concentration is extreme for these diagnostics:
the top 1% accounts for 99.47% and 98.70% of hidden energy in layers 4 and 5,
versus 3.10% in layer 42. This result is diagnostic and depends on the hidden
energy definition.

Dominant token positions are indices in the held-out `.pt` tensor, zero-based
within each 4,096-row test tensor. The tensors retain no token IDs or source
record IDs. Corpus provenance is recoverable from each layer's
`test_manifest.json` and `corpus_manifest.json`: the test split contains three
source files from the Python/system-header corpus, with file hashes and window
metadata. Mapping an energy-ranked row to source text requires retaining the
same manifest/window ordering; no such mapping was serialized in M22B JSON.

## B. V1 training-objective audit

**CONFIRMED.** Projection QAT (`training/train_layer_projection.py`) uses
batch elementwise MSE divided by the batch mean teacher squared value. This is
equivalent to a global MSE normalization for a fixed batch, and weights
high-energy examples more heavily than per-token normalized loss. Validation
selects the checkpoint by aggregate relative L2 only; mean cosine is logged but
not used for selection. Training uses deterministic seed 42, shuffled
permutation seed 12345, AdamW with zero weight decay, batch 64, gradient
clipping at 1, and no energy-stratified sampling.

Joint SwiGLU QAT (`training/train_layer_swiglu_joint.py`) uses the same global
MSE normalization independently for hidden, gate and up outputs. Its loss is
`hidden_nmse + 0.01 * gate_nmse + 0.01 * up_nmse`; the best checkpoint is
selected by aggregate SwiGLU relative L2. Down compensation uses the same
global MSE normalization and selects by aggregate deployed relative L2.
Progressive down compensation selects by aggregate INT4 block error, while
logging P95/P99 token error without using those values for selection.

**SUPPORTED HYPOTHESIS.** The objective can favor high-energy tokens and may
underrepresent broad moderate-error degradation. The source establishes this
weighting, but existing runs do not establish that it caused the layer 5/6
pattern or that normalized loss will improve full-model quality.

## C. M22C experiment preparation

`scripts/energy_loss_training.py` supports four isolated objectives while
keeping rank 3712, binary encoding, activation quantization and INT4 format
unchanged:

1. `v1_global`: exact V1 normalized global MSE control.
2. `token_normalized`: mean per-token MSE divided by each teacher token energy.
3. `combined`: weighted global and token-normalized MSE.
4. `combined_cosine`: combined loss plus cosine loss with near-zero-norm guards.

Optional energy-stratified sampling is deterministic and bounded. Checkpoint
selection records global relative L2, mean/median token relative L2, RMS token
error, P95/P99, cosine, and both global and token-normalized objectives; it
does not select on global L2 alone. The script refuses execution without
`M22C_AUTHORIZED=1`, `--execute`, explicit CUDA visibility, adequate memory and
fresh output paths.

## D. Rank versus representation

`scripts/rank_representation_comparison.py` prepares conventional floating
low-rank and binary-factor comparisons at representative ranks, including
activation-weighted measurements. It is preparation only: no new factors are
trained and no full matrices are expanded during this task. Existing
randomized top-64 spectra are insufficient to establish suitability at rank
3712.

## E. Full-model sensitivity preparation

`scripts/prepare_teacher_forcing_corpus.py` creates a deterministic, tokenizer
versioned teacher-forcing corpus from fixed coding prompts without loading the
model or modifying HumanEval. `scripts/selective_restoration_adapter.py` is a
reviewed adapter skeleton with explicit V1-preserving restoration hooks and
fail-fast placeholders; it cannot run until the project-specific model
loader, compact MLP replacement and logits path are supplied and reviewed.

This remains **BLOCKED** for execution. Cross-substitution already shows that
gate/up errors interact: at layer 5, binary/binary hidden error (5.86%) is
below either isolated branch (11.16% and 10.10%); at layer 42, interaction
instead worsens the result to 70.13%. Independent branch error is therefore
not sufficient for rank allocation.

## Acceptance criteria for GPU execution

- Reproduce V1 control metrics within `1e-5` relative L2.
- Report global relative L2, mean/median token relative L2, token RMS,
  P95/P99, mean cosine, and aggregate L2 with top 1%/5% energy tokens
  excluded.
- No NaN/Inf; near-zero teacher norms must be counted and guarded.
- Compare all four objectives on layers 5, 6 and 42 using identical seeds,
  batches, checkpoints and held-out inputs.
- Do not accept a candidate solely because global relative L2 improves.
- Require no regression in hidden cosine beyond 0.005 absolute and require
  improvement in at least one per-token metric before full-model testing.
- Full-model candidates require fixed teacher-forced sequences, KL, top-k
  agreement, logit deltas, and a short coding-generation regression.

## Resource estimates

Energy-loss training: GPU, approximately 2–4 GiB incremental per layer,
roughly 5–20 minutes per 1,000 steps depending on implementation and
validation frequency. CPU preparation and metric audits: under 2 GiB RSS and
under 1 GiB new artifacts. Rank comparison with bounded samples: 1–3 GiB RSS,
30–120 minutes CPU. Teacher-forcing corpus creation: under 1 GiB RSS and
seconds to minutes. Selective restoration: potentially 8–12 GiB GPU,
30–120 minutes per restoration matrix.

## Sources

- `research/m22b_diagnostics/results/independent_audit_test.json`
- `research/m22b_diagnostics/results/activation_error_test.json`
- `research/m22b_diagnostics/results/cross_substitution_test.json`
- `training/train_layer_projection.py`
- `training/train_layer_swiglu_joint.py`
- `training/train_layer_down_dense.py`
- `training/train_progressive_down.py`
- `training/activations/layer_05/real_coding_v1/test_manifest.json`
- `training/activations/layer_05/real_coding_v1/corpus_manifest.json`
