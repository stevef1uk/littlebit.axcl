# M55-R1 — Budget-Matched Residual Structured Operators Report

**Date:** 2026-12-04  
**Target:** Qwen2.5-Coder-14B-Instruct, Layer 27 MLP (`n_in=5120`, `n_mid=13824`)  
**Status:** Complete on Layer 27; no candidate passed Gate 3 (`<= 1.25×` dense INT4 G128).

---

## 1. Experimental Setup & Controls

- **Splits (`training/activations/layer_27/real_coding_v1/test.pt`):** `fit=[0:1024]`, `validation=[1024:2048]`, `evaluation=[2048:4096]`. **Historical reuse disclosure:** All splits reuse `test.pt`; evaluation is disjoint from fitting and validation, but is not an independent final test.
- **Quantization:** Simulated INT4 G128 (or per-row when `cols % 128 != 0`) with FP16-rounded scales (`clamp_min(1e-7).half()`).
- **Budgets:** `35 MiB`, `42 MiB`, and `46.9 MiB` total MLP storage (including INT4 weights, FP16 scales, 64B alignment, permutation indices, and headers).
- **Matched Layer 27 Baselines (`evaluation=[2048:4096]`):**
  - Dense FP32 teacher: `0.0000`
  - Dense INT4 G128: `relative_l2 = 0.1174`, `mean_token_relative_l2 = 0.1807` (Gate 3 caps: `<= 0.1467` and `<= 0.2259`)
  - Dense per-output-channel INT4: `relative_l2 = 0.2163`, `mean_token_relative_l2 = 0.3028`

---

## 2. Budget-Matched Comparison (Layer 27)

### Summary by Budget & Family (Unoptimized Initialization, Simulated INT4)

| Budget | Family | Best Config | Storage (MiB) | S Share | Rank `r` | MACs (MMACs) | FP32 Rel L2 | INT4 Rel L2 | Mean Tok Rel L2 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| **35 MiB** | **A** (Low-rank control) | `A_lr_b35_r1152` | `32.19` | `0.0%` | `1152` | `65.47` | `0.5233` | **`0.5374`** | `0.8524` |
| 35 MiB | **B** (`S + UV^T`) | `B_struct_plus_lr_b35_k16_r896` | `32.52` | `21.4%` | `896` | `64.19` | `0.5409` | `0.5469` | `0.8765` |
| 35 MiB | **C** (`S_perm + UV^T`) | `C_perm_struct_plus_lr_b35_k16_r896` | `32.63` | `21.4%` | `896` | `64.19` | `0.5422` | `0.5484` | `0.8794` |
| 35 MiB | **D** (`UV^T + S`) | `D_lr_plus_struct_b35_k16_r896` | `32.52` | `21.4%` | `896` | `64.19` | `0.5389` | `0.5515` | `0.8750` |
| **42 MiB** | **A** (Low-rank control) | `A_lr_b42_r1408` | `39.35` | `0.0%` | `1408` | `80.02` | `0.4937` | **`0.5103`** | `0.8086` |
| 42 MiB | **B** (`S + UV^T`) | `B_struct_plus_lr_b42_k16_r1152` | `39.67` | `17.8%` | `1152` | `78.74` | `0.5129` | `0.5211` | `0.8350` |
| 42 MiB | **C** (`S_perm + UV^T`) | `C_perm_struct_plus_lr_b42_k16_r1152` | `39.78` | `17.8%` | `1152` | `78.74` | `0.5136` | `0.5217` | `0.8365` |
| 42 MiB | **D** (`UV^T + S`) | `D_lr_plus_struct_b42_k16_r1152` | `39.67` | `17.8%` | `1152` | `78.74` | `0.5103` | `0.5256` | `0.8329` |
| **46.9 MiB** | **A** (Low-rank control) | `A_lr_b46.9_r1664` | `46.50` | `0.0%` | `1664` | `94.57` | `0.4635` | **`0.4832`** | `0.7645` |
| 46.9 MiB | **B** (`S + UV^T`) | `B_struct_plus_lr_b46.9_k16_r1408` | `46.83` | `15.9%` | `1408` | `93.29` | `0.4833` | `0.4940` | `0.7915` |
| 46.9 MiB | **D** (`UV^T + S`) | `D_lr_plus_struct_b46.9_k16_r1408` | `46.83` | `15.9%` | `1408` | `93.29` | `0.4809` | `0.4988` | `0.7897` |
| 46.9 MiB | **C** (`S_perm + UV^T`) | `C_perm_struct_plus_lr_b46.9_k16_r1344` | `46.18` | `15.9%` | `1344` | `89.65` | `0.4916` | `0.5054` | `0.8105` |

### Key Findings
1. **Pure low-rank beats `S + UV^T` at every budget:** At 35, 42, and 46.9 MiB, allocating `15–62%` of the parameter budget to a block-diagonal component `S` (unpermuted, activation-permuted, or reverse-order) consistently degrades reconstruction compared to spending 100% of the budget on activation-weighted SVD rank `r`.
2. **Error increases monotonically with structured share:** At 46.9 MiB, INT4 relative L2 degrades from `0.4832` (`S=0%`, `r=1664`) → `0.4940` (`S=15.9%`, `K=16`) → `0.5131` (`S=28.2%`, `K=8`) → `0.5228` (`S=45.4%`, `K=5`) → `0.5355` (`S=55.7%`, `K=4`).
3. **Bounded optimization with quantized validation selection:** On the top 3 candidates (`A_lr_b46.9_r1664`, `B_struct_plus_lr_b46.9_k16_r1408`, `D_lr_plus_struct_b46.9_k16_r1408`), quantized validation early stopping retained the SVD-initialized checkpoints (`0.4832`, `0.4940`, `0.4988`), all ~`4.1–4.2×` above the dense INT4 G128 baseline (`0.1174`).

---

## 3. Self-Tests, Runtime, and Memory Telemetry

- `m55_r1_screen.py --self-test`: `M55-R1 SELF TEST PASS`
- **Runtime:** `945.78 s` (15.8 min)
- **Peak Host RSS:** `1341.7 MiB`
- **Peak CUDA Allocated / Reserved:** `3714.2 MiB` / `4590.0 MiB`

---

## 4. Deliverables & Audit Archive

- Scripts: `m55_0_feasibility.py`, `m55_common.py`, `m55_r1_design.py`, `m55_r1_screen.py`
- Results: `m55_r1_design.json`, `m55_r1_layer27.json`
- Report: `M55_R1_REPORT.md`
- Audit archive: `experiments/m55/m55_r1_audit.tar.gz`
