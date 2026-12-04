# M22C handover

M22B’s apparent layer-5/6 discontinuity is partly a metric-definition
artifact. Aggregate final-MLP L2 and mean per-token hidden SwiGLU L2 measure
different tensors and reductions. Layers 4/5 still show concentrated hidden
energy, but excluding their top 1%/5% hidden-energy tokens barely changes mean
token error. Layer 42 has broad error and little top-energy concentration.

The V1 training source confirms global MSE normalization and aggregate-L2-only
checkpoint selection for projection, joint SwiGLU and dense down training.
This supports, but does not prove, an energy-weighting hypothesis.

Prepared, not executed:

- `scripts/metric_audit.py`
- `scripts/energy_loss_training.py`
- `scripts/rank_representation_comparison.py`
- `scripts/prepare_teacher_forcing_corpus.py`
- `scripts/selective_restoration_adapter.py`

No retraining or new GPU workload was launched. Full-model sensitivity remains
blocked until the project-specific loader/logits implementation is reviewed.
