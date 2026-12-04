# M22D — Complete executable research preparation

## Status

CPU implementation and execution are complete. No GPU execution, retraining,
V1 modification, HumanEval modification, dependency change, service change,
or publication occurred.

## A. CPU metric audit

The audit reused the M22B packed reconstruction arithmetic and independently
loaded teacher tensors on CPU. It evaluated the same 4,096 held-out rows for
layers 4, 5, 6, 27, 42 and 47. Full results are in
`results/metric_audit_test_v2.json`.

| layer | hidden aggregate | hidden mean token | hidden cosine | final aggregate | final mean token | final cosine |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 5.11% | 37.94% | 0.9257 | 5.25% | 27.96% | 0.9581 |
| 5 | 5.86% | 42.74% | 0.9064 | 5.81% | 36.23% | 0.9324 |
| 6 | 50.81% | 48.55% | 0.8769 | 46.81% | 41.27% | 0.9105 |
| 27 | 46.49% | 62.31% | 0.7808 | 38.55% | 59.30% | 0.8033 |
| 42 | 70.13% | 67.19% | 0.7325 | 69.45% | 66.16% | 0.7406 |
| 47 | 41.69% | 42.58% | 0.8973 | 35.27% | 38.69% | 0.9165 |

The final aggregate values reproduce the V1 values. The new audit additionally
reports median, RMS, P95, P99 and both energy-ranked exclusions. For example,
layer 5 final MLP aggregate L2 is 5.81%, but its mean token error is 36.23%;
excluding the highest-energy 1% gives 42.34% when ranked by hidden energy and
42.14% when ranked by final-output energy. Layer 42 remains broadly bad:
excluding 1%/5% changes final aggregate L2 only from 69.45% to 69.41%/69.20%.

The top-energy ranks are token rows, zero-based within each held-out tensor.
They were mapped to retained manifests. Dominant positions therefore have
source file, category, token start/count, activation offset and sequence hash
where available. The retained manifest identifies corpus provenance but does
not reconstruct source text.

CPU peak RSS was approximately 3.4 GiB with one thread; disk output was under
1 MiB. CUDA was explicitly disabled.

## B. Teacher-forcing corpus

`results/teacher_forcing_corpus_v3.json` contains five deterministic coding
sequences with prompts and reference continuations, token IDs, attention masks,
prompt/continuation boundaries, sequence hashes and tokenizer file SHA256
hashes. It is separate from training and HumanEval outputs.

## C. Selective restoration

`scripts/m22d_selective_restoration_adapter.py` is an actual loader, not a
placeholder. It reuses the Qwen config/checkpoint format, loads non-MLP
weights plus only selected original MLP weights, preserves legacy HybridMLP
layer zero when not restored, and streams compact layers 1–47 one at a time.
`build_original()` provides the original BF16 construction. The evaluation
script calculates cross-entropy, EOS probability, top-k/EOS agreement, KL and
cached-versus-uncached logit deltas.

CPU structural tests passed for range parsing and explicit rejection of
out-of-range layers. GPU model construction and logits evaluation were not
run under the M22D restriction. The adapter requires an explicit CUDA device
when manually executed and does not import HumanEval.

## D. Energy-aware training

`scripts/energy_loss_training.py` now reuses the project’s
`LittleBitLinear`, `STEBinary`, Joint-ITQ initialization, real-coding
activations, AdamW and gradient clipping. It implements V1 global,
token-normalized, combined and combined-plus-cosine objectives. Near-zero
teacher norms clamp at `1e-12`; V1 checkpoint selection remains aggregate
relative L2, while experimental modes select a combined
aggregate-plus-token-plus-cosine score and retain all metrics.

Deleted projection checkpoints are not assumed. Manual runs initialize from
the dense BF16 teacher with the existing ten-iteration Joint-ITQ procedure,
then write only to a fresh M22C result directory. This is intentionally not
executed by Copilot.

## Manual GPU commands

After review, run one experiment at a time:

```bash
export M22C_AUTHORIZED=1 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
nice -n 19 ionice -c 3 /home/stevef/dev/my_avitar/venv/bin/python \
  research/m22c_energy_aware/scripts/energy_loss_training.py \
  --execute --layer 5 --projection gate --mode v1_global --steps 1000
```

Repeat with `token_normalized`, `combined`, `combined_cosine`, then layers 6
and 42. For selective restoration:

```bash
export M22C_AUTHORIZED=1 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
nice -n 19 ionice -c 3 /home/stevef/dev/my_avitar/venv/bin/python \
  research/m22c_energy_aware/scripts/selective_restoration_eval.py \
  --execute --groups none 5 6 42 5,6,42 38-44 --include-original
```

Expected requirements: QAT approximately 2–4 GiB incremental VRAM per
projection and fresh checkpoint storage below 1 GiB per run; selective
restoration may require most of the 12 GiB GPU and should run one model at a
time. Keep at least 15 GiB free disk.

## Remaining blockers

- GPU QAT and full-model restoration quality remain unmeasured.
- The adapter’s physical full-model path needs a manual CUDA smoke test before
  trusting long selective-restoration runs.
- The rank/representation comparison remains prepared but was not executed.
- Corpus source text is represented by fixed continuations and manifest
  provenance; no external dataset was added.
