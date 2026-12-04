# M22A ranked hypotheses

1. **SUPPORTED HYPOTHESIS — layer-specific binary capacity/optimization
   mismatch.** The same rank 3712 and dimensions produce a sharp error
   transition: layer 5 test MLP 5.81%, layer 6 46.81%; layer 42 reaches
   69.45%, while layer 47 improves to 35.27%. Gate/up stage errors track the
   pattern. Supporting artifacts: `layer_metrics.csv`, per-layer
   `gate_proj/packed_evaluation.json`, `up_proj/packed_evaluation.json`.
   Contradiction: no retained weight-spectrum or effective-rank measurement.

2. **SUPPORTED HYPOTHESIS — up projection is often the limiting branch.**
   Layer 5 up test error is 28.20% versus gate 5.24%; layer 6 is 28.68%
   versus 6.19%; layer 42 is 57.42% versus 43.82%. This is not universal:
   layers 38–44 have both branches poor. Source: `layer_metrics.csv`.

3. **SUPPORTED HYPOTHESIS — down compensation is useful but cannot rescue
   upstream failure.** On layer 42, compensated FP32 is 69.14% and INT4 G32
   is 69.45%; on layer 4, compensation/FP32 is 3.79% and INT4 raises it to
   5.25%. Source: `complete_mlp_test_v1.json` and
   `down_proj_dense_v1/quantization_v1.json`.

4. **SUPPORTED HYPOTHESIS — residual activation quantization is a secondary
   cost in the worst layers.** Layer 42 residual test MLP is 69.32% versus
   ideal packed 69.24%; layer 4 is 4.73% versus 3.87%. Source:
   `residual_fp32_test_v1.json`.

5. **UNVERIFIED — activation outliers dominate aggregate relative L2.**
   Existing stage JSONs contain token percentiles and top-1%-energy fields for
   projections, but the retained activation tensors were not processed into
   per-token/per-channel distributions. This requires a bounded CPU run after
   HumanEval.

6. **UNVERIFIED — layer-indexing or teacher mismatch defect.** Source code
   uses `model.layers.{layer}.mlp.{gate,up}_proj.weight`, and the extractor
   publishes matching `layer_XX` datasets. Uniform dimensions and identical
   split manifests argue against a simple index shift, but a full independent
   hash/provenance audit remains advisable.

7. **UNVERIFIED — insufficient training duration is the main cause.** Projection
   histories commonly reach their best at steps 500–900 and then flatten or
   slightly regress; this supports checkpoint selection, not more training as
   a cure. Layer-specific joint histories and optimizer traces are retained,
   but additional training was not run.
