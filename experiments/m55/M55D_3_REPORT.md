# M55D-3 — Corrected Functional Distillation Report

**Date:** 2026-12-04  
**Target:** Qwen2.5-Coder-14B-Instruct, Layer 27 MLP (`training/activations/layer_27/m55d_coding_v1/`)  
**Status:** Complete within 30-minute budget (`392.9 s` = `6.55 min`). **Scientifically valid negative result:** all three architectures were genuinely trained and improved over initialization, but none met the `1.25×` dense INT4 G128 acceptance gate.

---

## 1. Execution Command & Environment

```bash
docker exec littlebit-pulsar2-gpu bash -lc 'cd /workspace && export PYTHONPATH=/workspace/experiments/m55 && timeout 1800 /workspace/evaluation/.venv/bin/python experiments/m55/m55d_3_distill.py --layer 27 --epochs 8 --extra-epochs 12 --deadline-seconds 1680 --output experiments/m55/m55d_3_results.json'
```

- **Software:** `torch 2.6.0+cu126`, `transformers 4.49.0`, `safetensors 0.5.3` (TF32 disabled).
- **Self-test:** `m55d_3_distill.py --self-test` (`M55D-3 SELF TEST PASS`) verified `balanced_loss` (`L_total = 0.5 * L_global + 0.5 * L_token`) against an independent scalar reference.
- **Dataset (`train`: 65,536 tokens, `validation`: 8,192 tokens; `evaluation.pt` never loaded):**
  - `train` internal exact row duplicates: `480 / 65,536`
  - `validation` internal exact row duplicates: `5 / 8,192`
  - Cross-split (`train ∩ validation`) exact row duplicates: `51` (e.g. identical position-0 tokens; reported without altering samples).
  - Normalization constants from `train_y`: `Q_mean = 4194.68`, `eps = 766.52` (1st percentile of positive `q_i`, floor `1e-12`).

---

## 2. Architectures & Storage Accounting

| Candidate | Params | Nominal INT4 G128 (MiB) | Aligned Storage (MiB, incl. 64B headers) | MACs/token | Seq. Depth |
|---|---:|---:|---:|---:|---:|
| **A: `narrowed_swiglu_6144`** | `94,371,840` | `46.40625` | `46.40643` (`48,660,672 B`) | `94,371,840` | `2` |
| **B: `shared_enc_r2048_m8192`** | `85,983,232` | `42.28125` | `42.28149` (`44,335,360 B`) | `85,983,232` | `3` |
| **C: `shared_enc_r3072_m6144`** | `84,934,656` | `41.76563` | `41.76587` (`43,794,688 B`) | `84,934,656` | `3` |

*(Nominal payloads exclude compiler graph/workspace overhead; all quantized evaluations use simulated dequantized FP32 execution with FP16-rounded scales, not native AX8850 INT4 execution.)*

---

## 3. Matched Validation Baselines (`8,192` tokens)

| Baseline | Rel L2 | Mean Tok Rel L2 | P50 | P90 | P95 | P99 | Mean Tok Cos | Agg Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense FP32 teacher | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` | `1.0000` |
| **Dense INT4 G128** | **`0.1160`** | **`0.1799`** | `0.1813` | `0.1898` | `0.1921` | `0.1968` | `0.9842` | `0.9935` |
| Dense INT4 per-row | `0.2145` | `0.3022` | `0.3033` | `0.3205` | `0.3253` | `0.3357` | `0.9563` | `0.9773` |
| **Acceptance (`1.25×` G128)** | **`<= 0.1450`** | **`<= 0.2249`** | — | — | — | — | — | — |

---

## 4. Initialization, LR Calibration, and Training Results

All three architectures selected `ridge_ratio = 1.0` for down-projection initialization compensation and `lr = 1e-4` in 128-step LR calibration (`AdamW`, `weight_decay=0.0`, `clip_grad_norm_=1.0`), then ran `8` complete shuffled epochs (`2,048` steps, `524,288` token visits) with `1`-epoch warmup and cosine decay. Architecture **A** was allocated `20` extended epochs (`5,120` steps).

| Candidate | Init INT4 (Rel / Tok) | Best Ep (FP32 / INT4) | Distilled FP32 (Rel / Tok) | Distilled INT4 G128 (Rel / Tok) | P50 / P90 / P95 / P99 (INT4) | Cos (Tok / Agg) | Per-Row INT4 (Rel / Tok) | Trained? |
|---|---:|---:|---:|---:|---|---:|---:|---|
| **A (`6144`)** | `0.3744 / 0.6001` | `3 / 3` | `0.3380 / 0.5394` | **`0.3532 / 0.5621`** | `0.566 / 0.651 / 0.676 / 0.727` | `0.8234 / 0.9359` | `0.3876 / 0.5986` | **Yes** (`Δ=13.4–17.6%`) |
| **B (`2048/8192`)** | `0.4210 / 0.6731` | `3 / 3` | `0.3628 / 0.5810` | `0.3956 / 0.6315` | `0.638 / 0.709 / 0.727 / 0.767` | `0.7762 / 0.9184` | `0.5015 / 0.7626` | **Yes** (`Δ=5.9–24.0%`) |
| **C (`3072/6144`)** | `0.4443 / 0.6754` | `3 / 2` | `0.3676 / 0.5872` | `0.4231 / 0.6374` | `0.642 / 0.717 / 0.738 / 0.780` | `0.7700 / 0.9097` | `0.4869 / 0.7741` | **Yes** (`Δ=4.0–20.5%`) |

*(Note: Extended 20-epoch run on **A** lowered training loss from `0.2033` to `0.0975`, but validation peaked at epoch 3 (`0.3534 / 0.5625`) and drifted to `0.3716 / 0.5897` by epoch 20 due to train-set overfitting.)*

**Conclusion:** Even with corrected balanced loss, LR calibration, complete shuffled epochs, and ridge-compensated initialization, compact 42–46.4 MiB replacements on Layer 27 reach `0.3532` INT4 relative L2 (`3.04×` dense INT4 G128 `0.1160`) and `0.5621` mean token relative L2 (`3.12×` dense INT4 G128 `0.1799`). All three fail the `1.25×` acceptance gate.

---

## 5. Deviations & Telemetry

- **Deviations from specification:** None. `evaluation.pt` and `evaluation_teacher_y.pt` were never loaded; `DESIGN.md` was not modified.
- **Telemetry:** Runtime `392.9 s` (`6.55 min` < `30 min`), Peak Host RSS `5,360.9 MiB`, Peak CUDA Allocated `3,756.5 MiB`, Peak CUDA Reserved `4,540.0 MiB`, Disk free after `77.6 GiB` (`< 10 MiB` added).
- **Deliverables:** `experiments/m55/m55d_3_distill.py`, `experiments/m55/m55d_3_results.json`, `experiments/m55/M55D_3_REPORT.md`, `experiments/m55/m55d_3_audit.tar.gz`.
