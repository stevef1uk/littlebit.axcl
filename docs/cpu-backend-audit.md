# CPU backend audit (Phase 0)

**Purpose:** map the existing CPU inference functionality, identify AXCL dependencies in
the CPU execution path, and decide what to retain, refactor or replace before any code is
moved.

**Primary sources inspected**

- `benchmarks/m62/m62_worker.cpp` (authoritative current runtime; 1271 lines)
- `benchmarks/m62/native_14b_m6_4k.cpp` (self-test/benchmark harness)
- `benchmarks/m60/native_14b_hybrid.cpp`, `benchmarks/m60/export_draft_05b_int4.cpp`
- `export/export_cpu_layers_int4.py`, `export/export_cpu_head_int4.py`
- `benchmarks/m62/export_tail_layers.cpp`
- `benchmarks/m62/m62_server.py`, `tool_protocol.py`

All line references are to `benchmarks/m62/m62_worker.cpp` unless stated otherwise.

---

## 1. CPU function inventory

| Function / type | Lines | Responsibility | Hardware coupling |
|---|---|---|---|
| `Block` | 99–103 | 20-byte INT4 block (`f32 scale` + `u8 q[16]`) | none |
| `MappedFile` | 105–136 | Read-only `mmap` of weight files | POSIX only |
| `load_f32_vec` | 138–147 | Load f32 vectors (norms/biases) | none |
| `read_ints` | 149–161 | Optional valid-token-id list (falls back to `0..151664`) | none |
| `rms_norm` | 163–168 | RMSNorm | none |
| `quantize_row` | 170–183 | Per-32 symmetric int8 activation quantization | none |
| `MatmulWorkspace` | 185–194 | Reusable qx/scales/attn buffers | none |
| `int4_matmul_bn<BATCH>` | 196–241 | NEON `vdotq_s32` INT4×INT8 matmul, OpenMP | ARM NEON |
| `apply_rope` | 243–257 | RoPE rotation | none |
| `TailLayer` | 260–405 | 14B target layers `38..47`: QKV, RoPE, GQA attention, KV, SwiGLU MLP | uses 14B `T_*` constants |
| `TailLayer::attend_bn_neon` | 296–366 | Batched GQA attention, unrolled for `q_per_kv=5` | ARM NEON |
| `TailLayer::step_bn` | 368–404 | One transformer layer for batch N | OpenMP + NEON |
| `HeadModel` | 407–482 | Final norm + INT4 LM head (`152064` vocab), greedy argmax over valid ids | uses `T_*` |
| `HeadModel::verify_m6_early` | 440–481 | Early-stop b4+b2 speculative verification | none beyond matmul |
| `DraftLayer` | 485–505 | 0.5B layer weights + KV cache | uses `D_*` |
| `DraftEngine` | 507–664 | **Complete 0.5B CPU model**: embed, 24 layers, attn, KV, final norm, head, greedy | uses `D_*` |
| `DraftEngine::attend_one` | 544–578 | Generic GQA attention (per-query loop) | ARM NEON |
| `DraftEngine::prefill` / `decode` / `predict` | 621–663 | Autoregressive CPU generation | OpenMP |

### Complete CPU-only forward pass?

**Yes for the 0.5B draft, no for the 14B target.**

- `DraftEngine` executes embedding → 24 transformer layers (attention + KV cache + SwiGLU
  MLP) → final norm → LM head → greedy token, entirely on CPU with no `axclrt*` calls. It
  is a genuine end-to-end CPU model for `Qwen2.5-Coder-0.5B-Instruct`.
- The 14B target has CPU code only for layers `38..47` plus the head. Layers `0..37` and
  the 14B embedding are NPU-only in the deployed path. There is no CPU path for the 14B
  embedding or layers `0..37`.
- Consequently Phase 1 generalises the `DraftEngine`/`TailLayer` code into a config-driven
  engine, first validated on the 0.5B model, rather than trying to run the 14B model on one
  Pi (which cannot fit in 8 GB).

---

## 2. AXCL dependencies in / around the CPU path

| Symbol | Lines | Dependency |
|---|---|---|
| `#include <axcl.h>` | 2 | AXCL SDK header |
| `ck(axclError, ...)` | 66–68 | AXCL error type |
| `query_cmm_mib()` | 70–81 | `popen("/usr/bin/axcl/axcl-smi")` |
| `DeviceBuffer` | 667–700 | `axclrtMalloc/Memset/Memcpy/Free` |
| `d2d_slice` | 691–699 | `axclrtMemcpy(DEVICE_TO_DEVICE)` |
| `ModelOwner` | 701–721 | `axclrtEngineLoadFromFile/CreateContext/GetIOInfo/...` |
| `AliasedSession` | 722–798 | `axclrtEngineCreateIO/SetInputBuffer...`, `RunSync` |
| `Full14BM6Engine` | 827–1129 | assembles NPU groups + CPU tail/head/draft |
| `main` | 1186–1270 | `axclInit`, `axclrtGetDeviceList`, `axclrtSetDevice`, `axclrtEngineInit/Finalize` |

### Translation-unit coupling

The CPU structs do not call AXCL, but they are physically coupled to it:

1. They live in the same TU as `<axcl.h>`; a CPU-only build of this file would fail without
   the SDK header.
2. They depend on global constants (`T_*` lines 31–42, `D_*` lines 45–53) rather than a
   model configuration object.
3. `Full14BM6Engine` interleaves CPU and NPU calls in `prefill`/`generate_speculative`, so
   the CPU step cannot be exercised independently without refactoring the assembly.

**Conclusion:** the CPU logic is extractable with minimal semantic change by copying the
structs into new files and replacing constants with `ModelConfig`. The AXCL code stays in
place untouched.

---

## 3. Hardcoded assumptions

| Assumption | Where | Impact for generalisation |
|---|---|---|
| 14B dims (`hidden=5120`, `inter=13824`, `q_heads=40`, `kv_heads=8`, `head_dim=128`, `vocab=152064`) | 31–42 | must become `ModelConfig` |
| 0.5B dims (`hidden=896`, `inter=4864`, `q_heads=14`, `kv_heads=2`, `head_dim=64`, `vocab=151936`) | 45–53 | must become `ModelConfig` |
| `MAX_POS=4096`, `SPEC_W=6`, `SPEC_K=5` | 42, 55–56 | constants for one speculative config |
| `BLOCK=32` | 57 | weight format constraint |
| `EPSILON=1e-6`, `ROPE_THETA=1e6` | 58–59 | must come from config |
| Qwen2 bias on Q/K/V; tied/untied LM head | 380–381, export scripts | optional-bias flags needed |
| GQA with `q_per_kv=5` unrolled in tail attention | 311–363 | need generic head loop |
| Greedy decoding only, masked by `valid_ids` | 421–431, 624–631 | extend sampling later |
| Block size 32 and offset-8 signed int4 | 99–103, 226 | format documented; no GGUF |
| `T_KV_LEN=4095`, prompt ≤4080, `max_tokens` ≤2048 | 41, 1232, 1246 | configurable limits |

---

## 4. Retain / refactor / replace

| Item | Decision | Notes |
|---|---|---|
| `benchmarks/m62/*`, `benchmarks/m44c/*` | **Retain untouched** | frozen AXCL reference baseline |
| `Block`, `MappedFile`, `rms_norm`, `quantize_row`, `apply_rope` | **Refactor (copy)** | move to `common/quantization`, `backends/arm_cpu` |
| `int4_matmul_bn` | **Refactor + extend** | keep NEON; add scalar and optional AVX2 |
| `TailLayer`/`DraftLayer`/head | **Refactor** | parameterise via `ModelConfig`, generic GQA |
| `DraftEngine` | **Refactor** | becomes `CpuModel` + layer list; keep parity tests |
| `DeviceBuffer`/`ModelOwner`/`AliasedSession`/`Full14BM6Engine` | **Retain in place** | AXCL backend; optional adapter later |
| `m62_server.py`, `tool_protocol.py` | **Reuse** | drive `littlebit-cpu` via same line protocol |
| Export scripts | **Retain + extend** | add manifest writer; do not change formats silently |
| Per-layer `metadata.json` | **Retain, not authoritative** | C++ ignores it today; manifest will supersede |

---

## 5. Missing functionality (to be delivered in Phase 1)

1. Generic `ModelConfig` and manifest (no hardcoded dims).
2. Manifest-driven `WeightShard` loader (named tensors + shapes) with validation.
3. Reusable CPU embedding + final norm + LM head for any supported model.
4. Generic multi-head/GQA attention (variable `q_per_kv`, head dim, bias flags).
5. Configurable sampling (greedy first; no speculative).
6. Standalone executable exposing the `READY/GEN/CHUNK/DONE/QUIT/BYE` protocol.
7. CMake build with independent `cpu` and `axcl` targets; no `axcl.h` in the CPU target.
8. Unit + numerical tests and a parity harness against `DraftEngine`.
9. KV-cache lifecycle across many decode steps (and eventual per-request separation).
10. Cross-architecture kernels: portable scalar (always) + AVX2 (OMEN) + NEON (Pi).

---

## 6. Numerical / validation notes

- Weight quantization: per-32 block, scale `max(max/7, -min/8)`, signed int4 stored offset
  +8, dequant `(nibble - 8) * scale`. Activations: symmetric int8 (`max/127`). Dot product
  accumulates `sum(int4*int8) * w_scale * act_scale`.
- Because the extracted kernels are copied verbatim, 0.5B output should match
  `DraftEngine` **exactly** (same operation order) on the same hardware. A tolerance is
  still defined for cross-architecture (scalar/AVX2/NEON) comparison because FP
  accumulation order differs.
- Proposed parity criterion: identical token IDs on fixed prompts; max abs logit delta
  documented per kernel (e.g. `<= 1e-4` for f32 reductions) before token equality is
  asserted.

---

## 7. Risks

| Risk | Mitigation |
|---|---|
| Model shards absent on OMEN/Pi | bootstrap: download 0.5B safetensors, run existing exporter |
| NEON cannot run on x86 OMEN | scalar reference + optional AVX2; validate NEON on a Pi at the gate |
| Hardcoded dims leak into extracted code | single `ModelConfig` plumbed in step 1; compile-time asserts removed |
| Accidentally breaking AXCL | separate CMake target; m62 files untouched; build AXCL target each step |
| KV memory at long context | per-layer budget calculation in manifest/loader; documented limits |
| Format drift | formats documented; exporters unchanged; manifest records block size/version |
