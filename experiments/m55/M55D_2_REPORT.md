# M55D-2 — Nonlinear Functional Distillation Report

**Date:** 2026-12-04  
**Target:** Qwen2.5-Coder-14B-Instruct, Layer 27 (`training/activations/layer_27/m55d_coding_v1/`)  
**Scope:** Stage 0 integrity checks + compact MLP distillation using `train` (`65,536`) and `validation` (`8,192`) only. `evaluation.pt` and `evaluation_teacher_y.pt` were **not loaded**.

---

## 1. Stage 0 — Dataset Integrity Checks

- **Shapes & dtypes:** `train.pt`, `train_teacher_y.pt` `[65536, 5120]` `float32`; `validation.pt`, `validation_teacher_y.pt` `[8192, 5120]` `float32`. All finite, manifest-aligned.
- **128-sample FP32 teacher recomputation (TF32 disabled):** `relative_l2 = 0.0`, `max_abs = 0.0` (< `1e-5` gate).
- **Exact duplicate input activation vectors:** `train = 480 / 65,536`, `validation = 5 / 8,192`.
- **Token-norm distributions:**

| Tensor | Mean | Std | Min | P01 | P50 | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train_x` | `23.08` | `1.76` | `16.99` | `19.16` | `23.10` | `25.59` | `26.63` | `39.31` |
| `train_y` | `42.53` | `48.85` | `22.03` | `27.69` | `39.86` | `50.77` | `58.12` | `1141.20` |
| `val_x` | `23.23` | `1.73` | `16.79` | `19.60` | `23.26` | `25.61` | `26.55` | `41.07` |
| `val_y` | `42.87` | `50.51` | `22.34` | `28.28` | `40.09` | `50.45` | `57.55` | `1141.20` |

---

## 2. Layer 27 Validation Distillation Results (`8,192` fresh tokens)

Matched `dense_int4_g128` validation baseline: `relative_l2 = 0.1160`, `mean_token_relative_l2 = 0.1799`, `mean_token_cosine = 0.9842`.

| Candidate | Storage (MiB) | MACs (MMACs) | Init INT4 Rel L2 | Distilled FP32 Rel L2 | Distilled INT4 Rel L2 | Mean Tok Rel L2 |
|---|---:|---:|---:|---:|---:|---:|
| `slim_swiglu_6144` | `46.41` | `94.37` | `0.3933` | `0.3821` | **`0.3933`** | `0.6311` |
| `slim_swiglu_5120` | `38.67` | `78.64` | `0.4244` | `0.4152` | `0.4244` | `0.6821` |
| `shared_enc_r1024_m8192` | `31.45` | `63.96` | `0.5078` | `0.4726` | `0.4860` | `0.7752` |
| `factorized_lr_r1536` | `42.93` | `87.28` | `0.4937` | `0.4764` | `0.4937` | `0.7903` |

**Observations:**
1. All compact candidates (`31.45–46.41 MiB`) remain `3.39–4.26×` above the matched `dense_int4_g128` validation error (`0.1160`).
2. `slim_swiglu_6144` (`46.41 MiB`, `55.6%` reduction, 3 standard dense projections) achieved the lowest distilled INT4 error (`0.3933` rel L2, `0.6311` mean token rel L2).
3. FP32 distillation improved validation slightly (`0.3933 -> 0.3821` for `slim_swiglu_6144`, `0.5078 -> 0.4726` for `shared_enc_r1024_m8192`), but INT4 G128 quantization erased most of the gain when trained without QAT/STE.

---

## 3. Runtime & Memory Telemetry

- **Script:** `experiments/m55/m55d_2_distill.py`
- **Runtime:** `95.4 s`
- **Peak RSS:** `5662.9 MiB`
- **Peak CUDA Allocated / Reserved:** `5314.4 MiB` / `5826.0 MiB`
- **Audit archive:** `experiments/m55/m55d_2_audit.tar.gz`
