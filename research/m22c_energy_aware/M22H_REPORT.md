# M22H — Corpus Recovery and Difficult-Layer Replication

## Status

This report records verified M22H results to date.

## Corpus recovery

The original corpus manifests reference 74 training sequences, 9 validation
sequences, and 9 test sequences. Their source and sequence manifests were
replayed using hash-verified replacements:

- Python sources: local CPython 3.12.12 files.
- System headers: files recovered from the retained `pulsar2:4.2` container.
- Source remapping: `results/m22h/recovered_sources/source_remapping.json`.

The isolated streaming extractor replayed the teacher model through layer 42
and published only regenerated layers 06 and 42 under
`results/m22h/regenerated/`. Peak GPU memory was 675.8 MiB.

Both regenerated datasets have the expected shapes:

- Train: `(32768, 5120)`, float32.
- Validation: `(4096, 5120)`, float32.
- Test: `(4096, 5120)`, float32.

Train, validation, and test manifests are identical to the retained layer
metadata for both layers. All tensor values are finite. Regenerated test
tensors are exactly equal to the retained test tensors for both layers
(maximum absolute difference zero).

## Projection experiments

Fresh V1 global-normalized-MSE projection controls were trained for gate and
up projections on layers 06 and 42. Matched exact-nonlinear gate experiments
were then trained with the V1 up projection fixed. All runs used rank 3712,
the existing binary representation, Joint-ITQ initialization, the historical
optimizer and training budget, and isolated output roots.

## Joint SwiGLU results

Validation-selected best joint MLP errors before dense down compensation:

| Layer | V1 control | Exact nonlinear gate |
|---|---:|---:|
| 06 | 43.2279% | 43.4919% |
| 42 | 60.7100% | 60.5879% |

The nonlinear gate objective was slightly worse than V1 on layer 06 and
slightly better on layer 42 at the joint SwiGLU stage. This does not support
adopting the objective as a general default without the down-compensation and
INT4 results.

Peak joint-training VRAM was approximately 4.25 GiB. The best checkpoints
were selected from validation histories; test results have not been used for
selection.

## Down compensation and INT4-G32

| Layer | Objective | Validation FP32 | Validation INT4-G32 | Test FP32 | Test INT4-G32 |
|---|---|---:|---:|---:|---:|
| 06 | V1 | 41.6023% | 42.1273% | 46.0508% | 46.4856% |
| 06 | Nonlinear gate | 42.2016% | 42.6515% | 46.5446% | 47.0384% |
| 42 | V1 | 59.4749% | 59.9085% | 69.1036% | 69.4032% |
| 42 | Nonlinear gate | 59.4562% | 59.8750% | 69.2338% | 69.5256% |

Relative to the matched V1 controls, the nonlinear gate objective was worse
after compensation on layer 06 (1.44% relative FP32 validation degradation and
1.24% INT4-G32 degradation). On layer 42 it produced only a negligible
validation improvement (0.03% FP32 and 0.06% INT4 relative), while test error
was slightly worse. The layer-04 gain therefore does not generalize to these
difficult layers under this matched experiment.

Validation and test metrics include mean token error, P95 token error and
cosine in the per-run `evaluation/results.json` files. Checkpoint selection
used validation data; test data was reserved for final reporting.

The per-token results show that layer 06 remains materially easier than layer
42. For example, V1 validation mean/P95 token error is 38.13%/63.84% on
layer 06 versus 58.24%/72.34% on layer 42. On test, the corresponding values
are 40.00%/64.37% and 65.75%/79.88%. INT4-G32 changes these values only
slightly, so the difficult-layer limitation is primarily the gate/up/SwiGLU
approximation rather than the final down quantizer.

## Functional sensitivity diagnostics

The completed M22F audit provides the direct functional attribution control.
On layer 04 test data, V1 gate error weighted by teacher up activation and the
SiLU derivative was 24.25%, while exact nonlinear gate substitution error was
24.14%; the corresponding up substitution error was only 3.02%. Token-gate
training reduced these to 13.84% and 13.66%, respectively, with a 1.17%
interaction term. Gate/up error correlation was approximately zero. This
supports gate sensitivity as a real layer-04 mechanism, but the M22H results
show that it is not sufficient to predict difficult-layer improvements.

The M22H joint checkpoints preserve separate gate and up histories. Their
pre-compensation joint results and final down-compensation results are
therefore attributable to the same fixed-up, matched-rank comparison rather
than to a post-hoc metric change.

The retained V1 compact test audit gives the energy context for these layers:

| Layer | Output | Aggregate L2 | Mean token | P95 token | Cosine | Top 1% energy |
|---|---|---:|---:|---:|---:|---:|
| 06 | SwiGLU hidden | 50.81% | 48.55% | 69.91% | 0.8769 | 19.51% |
| 06 | Final MLP | 46.81% | 41.27% | 64.75% | 0.9105 | 22.61% |
| 42 | SwiGLU hidden | 70.13% | 67.19% | 80.41% | 0.7325 | 3.10% |
| 42 | Final MLP | 69.45% | 66.16% | 80.10% | 0.7406 | 3.14% |

These are the historical compact V1 test outputs, not the new nonlinear
checkpoints. Excluding the highest-energy 1% changes final-MLP aggregate
error from 46.81% to 48.58% on layer 06 and from 69.45% to 69.41% on layer
42. Thus layer 06 has moderate energy concentration, while layer 42's error
is broad and is not explained by a few dominant tokens. The complete
cross-exclusion values are retained in
`results/metric_audit_test_v2.json`.

## Resources

The M22H result tree currently occupies approximately 26 GiB, leaving
approximately 20 GiB free on the workspace filesystem. Joint-training peak
VRAM was approximately 4.25 GiB; streaming extraction peak VRAM was 675.8 MiB.

## M22H conclusion

M22H establishes reproducible difficult-layer data and rejects the nonlinear
gate objective as a universal default. Layer 06 showed a small degradation
after full compensation; layer 42 was effectively neutral on validation and
slightly worse on test. The next investigation should separate rank,
representation, initialization, optimization budget, objective, and
activation-distribution effects rather than applying the layer-04 objective
globally.

## Remaining work

- Functional sensitivity interpretation for layers 06 and 42.
- Fresh independent coding corpus preparation.
