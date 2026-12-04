# M22C execution plan

Preparation only; do not run until GPU authorization is explicit.

## Metric audit

After supplying a reviewed tensor adapter:

```bash
export M22C_AUTHORIZED=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
nice -n 19 ionice -c 3 python research/m22c_energy_aware/scripts/metric_audit.py \
  --execute --layers 5 6 42 --split test
```

The current script intentionally stops without an adapter rather than
silently loading the full model.

## Energy-aware loss comparison

Run one layer and objective at a time, retaining fresh result names:

```bash
export M22C_AUTHORIZED=1 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
nice -n 19 ionice -c 3 python research/m22c_energy_aware/scripts/energy_loss_training.py \
  --execute --layer 5 --mode v1_global --steps 1000
```

Repeat for `token_normalized`, `combined`, and `combined_cosine`, then layers
6 and 42. A reviewed training adapter must be connected before this command
can train; the current implementation only writes the guarded experiment
specification.

## Rank/representation comparison

```bash
export M22C_AUTHORIZED=1 CUDA_VISIBLE_DEVICES=""
nice -n 19 ionice -c 3 python research/m22c_energy_aware/scripts/rank_representation_comparison.py \
  --execute --layers 5 6 42 --ranks 1024 2048 3712 4608
```

## Teacher-forcing corpus

```bash
export M22C_AUTHORIZED=1 CUDA_VISIBLE_DEVICES=""
nice -n 19 ionice -c 3 python research/m22c_energy_aware/scripts/prepare_teacher_forcing_corpus.py \
  --execute --tokenizer checkpoints/Qwen2.5-Coder-14B-Instruct
```

The selective restoration harness remains blocked until
`selective_restoration_adapter.py` is replaced by a reviewed project-specific
adapter implementing `build()` and `teacher_forced_logits()`.

## Acceptance and stop conditions

Stop on NaN/Inf, memory pressure, HumanEval activity, less than 15 GiB free
disk, or any mismatch against the V1 control larger than `1e-5` relative L2.
Do not select a checkpoint using aggregate L2 alone.
