# M22B diagnostic preparation handover

Preparation only was completed. No M22B script was executed, no tensor was
loaded, and no existing V1/HumanEval asset was changed.

## Prepared scripts

- `scripts/audit_compact_mlp.py`: independent packed-factor, scale, residual
  quantization, SwiGLU and INT4-down reconstruction for layers 4, 5, 6, 27,
  42 and 47. Reproduces the existing held-out metric before analysis.
- `scripts/activation_error_analysis.py`: bounded token/channel/error
  distributions, energy-tail exclusion, RMS/kurtosis and teacher-energy
  concentration.
- `scripts/cross_substitution.py`: original/binary gate/up combinations for
  layers 5, 6 and 42 with original down projection.
- `scripts/selective_restoration_harness.py`: explicit adapter-based
  teacher-forced full-model sensitivity harness. It does not import or alter
  the HumanEval scripts.
- `scripts/rank_suitability.py`: bounded CPU randomized SVD diagnostics; it
  reports a truncated approximation, not a full effective-rank proof.
- `scripts/adaptive_rank_plan.py`: fixed-total unequal-rank, higher-rank and
  dense-INT4 fallback storage/MAC planning.
- `scripts/guards.py`: requires `--execute`, `M22B_AUTHORIZED=1`, explicit
  `CUDA_VISIBLE_DEVICES`, no active HumanEval, memory and disk reserves.

## Review-only preparation checks

```bash
python -m py_compile research/m22b_diagnostics/scripts/*.py
```

No experiment command should be run until explicit authorization.

## Later execution commands

Use one command at a time, with fresh output filenames and the project
environment. For GPU experiments:

```bash
export M22B_AUTHORIZED=1 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
nice -n 19 ionice -c 3 python research/m22b_diagnostics/scripts/audit_compact_mlp.py --execute
```

```bash
nice -n 19 ionice -c 3 python research/m22b_diagnostics/scripts/activation_error_analysis.py --execute
```

```bash
nice -n 19 ionice -c 3 python research/m22b_diagnostics/scripts/cross_substitution.py --execute
```

For CPU rank diagnostics, set `CUDA_VISIBLE_DEVICES=""`; estimated peak RSS
is 1–3 GiB despite the bounded matrix approach, so run only with at least
8 GiB available and after HumanEval:

```bash
export M22B_AUTHORIZED=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
nice -n 19 ionice -c 3 python research/m22b_diagnostics/scripts/rank_suitability.py --execute
```

The adaptive plan is metadata-only but still requires explicit authorization:

```bash
export M22B_AUTHORIZED=1 CUDA_VISIBLE_DEVICES=""
python research/m22b_diagnostics/scripts/adaptive_rank_plan.py --execute
```

Selective restoration requires a separately reviewed adapter and fixed token
IDs. It must not point at `evaluation/run_humaneval_overnight.py`:

```bash
export M22B_AUTHORIZED=1 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
nice -n 19 ionice -c 3 python research/m22b_diagnostics/scripts/selective_restoration_harness.py \
  --execute --adapter /path/to/reviewed_m22b_adapter.py \
  --input /path/to/fixed_teacher_forcing_ids.pt
```

## Estimated resources and order

1. Independent audit: 10–25 minutes GPU, roughly 2–4 GiB incremental GPU
   memory per layer, 0.5 GiB host RAM, 1–2 GiB outputs.
2. Activation/error analysis: 15–40 minutes GPU/CPU, 1–3 GiB GPU, 0.5–1 GiB
   RAM, small JSON outputs.
3. Cross-substitution: 15–30 minutes GPU, 3–6 GiB GPU depending on down
   weights, 1–2 GiB RAM.
4. Rank diagnostics: 30–120 minutes CPU, 1–3 GiB RSS, no GPU; run after all
   GPU work.
5. Selective restoration: 30–120 minutes per matrix depending on the adapter,
   potentially most of the 12 GiB GPU; use short fixed sequences first.
6. Adaptive-rank plan: seconds, metadata only.

Recommended order is audit → activation/error → cross-substitution →
selective-restoration pilot → rank diagnostics → adaptive-rank training plan.
Do not train until these results identify whether capacity, calibration,
nonlinear interaction or full-model sensitivity is limiting.

## Missing or blocked inputs

- Full-model selective restoration still needs a reviewed adapter and fixed
  teacher-forced token-ID corpus.
- Activation diagnostics require post-HumanEval authorization.
- Rank suitability is approximate unless a larger CPU memory budget is
  approved.
- No new factors or higher-rank checkpoints exist; adaptive-rank scripts only
  calculate storage/MAC implications.
