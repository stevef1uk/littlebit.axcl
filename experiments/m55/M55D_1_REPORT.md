# M55D-1 — Layer 27 Activation Recovery & Expansion Report

**Date:** 2026-12-04  
**Target:** Qwen2.5-Coder-14B-Instruct, Layer 27 (`post_attention_layernorm` MLP inputs + FP32 teacher MLP outputs)  
**Status:** Stage A and Stage B completed within all resource and deadline limits. No student training performed.

---

## 1. Stage A — Original Dataset Recovery & Verification

- **Script:** `training/stream_teacher_m55d.py` (derived from `training/stream_teacher_activations.py`, supporting independent `--source-dir`, `--state-dir`, `--output-dir`, `--verify-against`, and `--deadline-seconds`, stopping immediately after capturing layer 27 `post_norm(hidden)`).
- **Output:** `training/activations/layer_27/real_coding_v1_recovered/{train,validation,test}.pt`
  - `train`: `[32768, 5120]` `torch.float32` (74 sequences, 31 files)
  - `validation`: `[4096, 5120]` `torch.float32` (9 sequences, 3 files)
  - `test`: `[4096, 5120]` `torch.float32` (9 sequences, 3 files)
- **Verification against original `training/activations/layer_27/real_coding_v1/test.pt`:**
  - `shape`: `[4096, 5120]`, `dtype`: `torch.float32`
  - `exact_equal`: **`true`**
  - `max_abs`: **`0.0`**
  - `relative_l2`: **`0.0`**
  - `mean_token_relative_l2`: **`0.0`**
  - `all_finite`: **`true`**, `passed`: **`true`**
- **Original files untouched:** `training/activations/layer_27/real_coding_v1/test.pt` and `training/activations/streaming_teacher_v1/residual_state.pt` were never modified.

---

## 2. Stage B — Expanded Dataset (`m55d_coding_v1`)

- **Corpus builder:** `training/build_m55d_corpus.py` (deterministic `seed=55`, excludes `/encodings/`, `/test/`, `/__pycache__/`, `/pydoc_data/`, `/idle_test/`, `/turtledemo/`, `unicodedata`, `charsets`).
- **Output:** `training/activations/layer_27/m55d_coding_v1/`
  - `train.pt` & `train_teacher_y.pt`: `[65536, 5120]` `torch.float32` (140 sequences, 66 files; reuses historical `train` sources only, excludes all historical `validation`/`test` sources).
  - `validation.pt` & `validation_teacher_y.pt`: `[8192, 5120]` `torch.float32` (18 sequences, 10 fresh files disjoint from train and all historical splits).
  - `evaluation.pt` & `evaluation_teacher_y.pt`: `[8192, 5120]` `torch.float32` (18 sequences, 10 fresh files disjoint from train, validation, and all historical splits).
- **Teacher MLP outputs:** `training/generate_m55d_teacher_outputs.py` computed `Y = down(SiLU(gate(X)) * up(X))` in FP32 (`allow_tf32=False`, batch size 128) from original BF16 checkpoint weights. All tensors verified finite.

---

## 3. Resource & Telemetry Summary

| Stage | Runtime (s) | Peak RSS (MiB) | Peak CUDA Alloc (MiB) | Peak CUDA Reserved (MiB) | Disk Added |
|---|---:|---:|---:|---:|---:|
| Stage A (`stream_teacher_m55d.py`) | `75.94` | `14,328.5` | `266.4` | `300.0` | `801 MiB` + `401 MiB` state |
| Stage B extract (`stream_teacher_m55d.py`) | `132.82` | `21,882.4` | `266.4` | `340.0` | `1.6 GiB` (`X`) + `801 MiB` state |
| Stage B teacher (`generate_m55d_teacher_outputs.py`) | `4.68` | `5,491.4` | `843.5` | `870.0` | `1.6 GiB` (`Y`) |
| **Total** | **`213.44`** (`3.56 min`) | `21,882.4` | `843.5` | `870.0` | **`~5.17 GiB`** (`< 8 GiB` limit) |

- Wall-clock limit: `15 min` (completed in `3.56 min`).
- Disk limit: `<= 8 GiB` additional (`~5.17 GiB` used; `~48 GiB` remaining free).
- No incomplete stages, resource-limit violations, or blockers.

---

## 4. Deliverables & Audit Archive

- Scripts: `training/stream_teacher_m55d.py`, `training/build_m55d_corpus.py`, `training/generate_m55d_teacher_outputs.py`
- Manifests & summaries: `training/activations/layer_27/real_coding_v1_recovered/summary.json`, `training/activations/m55d_coding_v1_corpus/*.json`, `training/activations/layer_27/m55d_coding_v1/{summary.json,teacher_summary.json,*_manifest.json}`
- Report: `experiments/m55/M55D_1_REPORT.md`
- Audit archive (no `.pt` weights/activations): `experiments/m55/m55d_1_audit.tar.gz`

Awaiting approval before starting M55D-2 student training.
