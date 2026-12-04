# M55 — LittleBit V2 Structured Operator Research Report

**Date:** 2026-12-04  
**Target:** Qwen2.5-Coder-14B-Instruct, Layer 27 MLP (`n_in=5120`, `n_mid=13824`)  
**Status:** Stopped at Layer 27 screening gate (no candidate passed Gate 3).

---

## 1. Distinction of Evidence

1. **Mathematical feasibility (`M55-0`):** Exact parameter, INT4+FP16-scale+alignment storage, MACs/token, intermediate size, and sequential operation depth calculated from `5120 × 13824` dimensions (`m55_0_feasibility.py`).
2. **Numerical reconstruction quality (`M55A`–`M55C`):** Measured on Layer 27 `real_coding_v1/test.pt` (`fit=[0:1024]`, `validation=[1024:2048]`, `evaluation=[2048:4096]`) against the original BF16 weights executed in FP32. **Historical reuse disclosure:** All splits reuse `test.pt`; evaluation is disjoint from fitting/validation but is not an independent final test.
3. **Physical AX8850 hardware feasibility:** All M55 structured operators (batched Kronecker, batched block-diagonal with channel permutation, and block-butterfly) remain **hypothetical** on AX8850; no AXModels were compiled or run on NPU. Scalar butterfly (`14` sequential sparse stages on `16,384` elements) is **unsupported** on AX8850.

---

## 2. M55-0 Analytical Feasibility Gate

Dense INT4 G128 baseline (`3` matrices of `13824 × 5120` with FP16 scales, 64B aligned):
- **Storage:** `109,486,080` bytes (`104.41 MiB`)
- **MACs/token:** `212,336,640` (`212.34 MMACs`)
- **Gate 1 (payload reduction >= 55%):** `<= 46.99 MiB` per layer.
- **Gate 2 (compute credible):** `<= 1.25×` dense MACs (`<= 265.42 MMACs`) and low sequential depth.

**Rejected at M55-0 (before GPU execution):**
- `kron_64x64_t64`: `275.25 MMACs` (`1.30×` dense) — fails compute gate.
- `kron_256x256_t64`: `304.74 MMACs` (`1.44×` dense) — fails compute gate.
- `blockdiag_b1024_s3`: `61.49 MiB` (`41.1%` reduction) — fails 55% payload gate.
- `scalar_butterfly_16384`: `14` sequential sparse gather/scatter stages per projection (`28` sequential ops/MLP) — fails hardware/depth gate.

All other configurations in `m55_0_feasibility.json` passed M55-0 and were screened numerically.

---

## 3. Layer 27 Numerical Results

### Matched Baselines (`evaluation=[2048:4096]`)
| Baseline | Relative L2 | Mean Token Rel L2 |
|---|---:|---:|
| Dense FP32 (teacher) | `0.0000` | `0.0000` |
| Dense INT4 G128 (FP16 scales) | `0.1174` | `0.1807` |
| Dense INT4 per-output-channel | `0.2163` | `0.3028` |
| **Gate 3 threshold (`1.25×` INT4 G128)** | **`<= 0.1467`** | **`<= 0.2259`** |

### Best / Pareto-Optimal Configurations per Family (Evaluated in Simulated INT4)

| Family | Best INT4 Configuration | Storage (MiB) | Payload Reduction | MACs/token (MMACs) | Fitted FP32 Rel L2 | Final INT4 Rel L2 | Mean Token Rel L2 | Mean Token Cosine | Gate 3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **M55A** | `kron_256x256_t32` | `3.17` | `96.97%` | `152.37` | `0.9769` | `0.9760` | `0.9997` | `0.0227` | **FAIL** |
| **M55B** | `blockdiag_b128_s2_stride_act_mix` | `5.92` | `94.33%` | `11.84` | `0.6394` | `0.7190` | `1.0238` | `0.0692` | **FAIL** |
| **M55C** | `block_butterfly_b128_s2` | `7.77` | `92.56%` | `15.73` | `0.6367` | `0.6853` | `1.0148` | `0.0705` | **FAIL** |

*(In M55A, `kron_128x128_t64` reached `0.9944` FP32 / `0.9937` INT4 at `232.00 MMACs`; because initial SVD reconstruction was `>0.97` across all Kronecker families, bounded fitting was not run. In M55B, `blockdiag_b128_s3_monarch` achieved the lowest FP32 fitted error `0.6376` but quantized to `0.8983` INT4; `blockdiag_b1024_s2_monarch` achieved `0.7782` INT4 at `55.6%` reduction.)*

**Key conclusion:** Pretrained Qwen2.5-Coder-14B MLP weights do not exhibit Kronecker, small-block-diagonal, or block-butterfly structure. Even after bounded activation-aware fitting on `fit` tokens, the best structured INT4 representation (`block_butterfly_b128_s2`, `0.6853` relative L2) has **5.84× higher error** than the dense INT4 G128 baseline (`0.1174`). Per protocol, testing stopped at Layer 27.

---

## 4. Self-Tests, Runtime, and Memory Telemetry

All self-tests passed in `littlebit-pulsar2-gpu` (`evaluation/.venv/bin/python`):
- `m55a_kronecker.py --self-test`: `M55A SELF TEST PASS`
- `m55b_blockdiag.py --self-test`: `M55B SELF TEST PASS`
- `m55c_butterfly.py --self-test`: `M55C SELF TEST PASS`

| Script | Runtime (s) | Peak RSS (MiB) | Peak CUDA Alloc (MiB) | Peak CUDA Reserved (MiB) |
|---|---:|---:|---:|---:|
| `m55a_kronecker.py` | `28.81` | `1025.2` | `2895.7` | `3960.0` |
| `m55b_blockdiag.py` | `27.03` | `1270.3` | `3171.3` | `3672.0` |
| `m55c_butterfly.py` | `5.17` | `1271.2` | `2935.7` | `3774.0` |

---

## 5. Deliverables & Audit Archive

- Scripts: `m55_0_feasibility.py`, `m55_common.py`, `m55a_kronecker.py`, `m55b_blockdiag.py`, `m55c_butterfly.py`
- Results: `m55_0_feasibility.json`, `m55a_layer27.json`, `m55b_layer27.json`, `m55c_layer27.json`
- Report: `M55_REPORT.md`
- Audit archive: `experiments/m55/m55_audit.tar.gz`
