# Phase 1 implementation plan — standalone ARM CPU backend

**Goal (milestone):** a complete, standalone, **AXCL-independent** CPU inference engine
that loads and runs a supported model on one machine, validated first on
`Qwen2.5-Coder-0.5B-Instruct`, with the existing AXCL backend still building and working.

**Gate:** no Phase 2 (distributed) work starts until every acceptance criterion here passes.

**Decisions (confirmed):**
- First complete-CPU model target: **0.5B**.
- Build system: **CMake** (new targets; AXCL build untouched).
- Layout: **new parallel tree** (`common/`, `backends/arm_cpu/`, `tests/`, `server/`).
- Development: **OMEN x86-64 first**, then validate on a Raspberry Pi 5.

---

## 1. Prerequisites / bootstrap

### 1.1 Model artifacts (owner action)
Place `Qwen2.5-Coder-0.5B-Instruct` at
`/home/stevef/dev/littlebit.axcl/checkpoints/Qwen2.5-Coder-0.5B-Instruct/` with at least:
`model.safetensors` (+ index if sharded), `config.json`, `tokenizer.json`,
`tokenizer_config.json`. The existing exporter requires `model.safetensors` exactly
(`benchmarks/m60/export_draft_05b_int4.cpp:307`).

Then (I run, after approval):
```
g++ -O2 -std=c++17 benchmarks/m60/export_draft_05b_int4.cpp -o /tmp/export_draft_05b
/tmp/export_draft_05b      # writes models/cpu_draft_05b_int4/ + per-layer dirs
```
The BF16 embedding used by the draft (`models/qwen_coder_05b_s4_ctx1024/…bfloat16.bin`) must
be produced by the embeddings exporter (generalise `export/export_14b_embeddings.py` to the
0.5B checkpoint for Phase 1). No weights are committed (gitignored).

### 1.2 Toolchain
- OMEN: g++ 14.2, CMake 3.31.6, AVX2 present. No aarch64 cross-compiler (optional install
  `g++-aarch64-linux-gnu` + `qemu-aarch64` for early smoke; not required for the gate).
- Pi (gate): 64-bit Raspberry Pi OS, g++/make present; **CMake must be installed**
  (`rpi5d` currently lacks it; `apt install cmake` requires approval). No AXCL installed on
  the CPU target.

### 1.3 Environment facts to record
- Live cluster addresses: `rpi5b = 192.168.10.2` (password auth), `rpi5d = 192.168.10.6`
  (key auth). Old `192.168.1.60` is unreachable. `/mnt/gluster` holds git/k8s data, not
  models.

---

## 2. x86-first kernel strategy

NEON (`vdotq_s32`) cannot execute natively on x86. Strategy:

- **Scalar reference** kernels: portable C++, always compiled, used for correctness and on
  any host without SIMD.
- **AVX2** kernels: optional on OMEN for realistic speed during development.
- **NEON** kernels: extracted verbatim, compiled only under `__aarch64__`.
- Tests compare scalar ↔ AVX2 (OMEN) and scalar ↔ NEON (Pi) against a NumPy reference.
- **End-to-end token generation and NEON parity are validated on the Pi at the gate**, not on
  x86.

---

## 3. Incremental steps

Each step must build and pass its own tests before the next begins. The AXCL target is
rebuilt every step to prove it still compiles.

### S1 — Repository skeleton + CMake (no logic moved)
- Add `CMakeLists.txt` with targets: `littlebit_common`, `littlebit_cpu` (no AXCL includes),
  `littlebit_axcl` (existing `benchmarks/m62/m62_worker.cpp`, unchanged), `littlebit_tests`.
- Add `-DLITTLEBIT_FORCE_SCALAR` option and `-mcpu=cortex-a76` only on aarch64.
- **Test:** `cmake --build` on OMEN and Pi; `grep -R axcl backends/arm_cpu common/` is empty;
  AXCL target builds.
- **Exit:** CPU target links with no `-laxcl*` and no `<axcl.h>`.

### S2 — Quantization + block math (copy)
- `common/quantization/quant_block.{h,cpp}`: `Block`, dequant reference, activation
  quantize, scalar `int4_matmul_bn`.
- **Tests (`tests/unit`):** random blocks quantized/dequantized vs NumPy; scalar matmul vs
  float64 reference; block byte-size assertions.
- **Exit:** scalar matmul max-abs error within tolerance vs reference.

### S3 — SIMD kernels
- `backends/arm_cpu/neon_matmul.cpp` (verbatim from `m62_worker.cpp:196`), `x86_matmul.cpp`
  (AVX2), dispatch in `quantized_matmul.cpp`.
- **Tests:** scalar vs AVX2 on OMEN; scalar vs NEON on Pi; same inputs/weights.
- **Exit:** documented logit tolerance met on both architectures.

### S4 — Norm, RoPE, KV cache
- Extract `rms_norm`, `apply_rope`; add `KVCache` (per-layer, positions, reset).
- **Tests:** norm vs reference; RoPE vs reference; KV write/read at multiple positions,
  reset, bounds (`pos >= max_positions` throws).
- **Exit:** KV correct across ≥ 512 steps.

### S5 — Generic attention + transformer layer
- `attention.cpp` + `transformer_layer.cpp`, parameterised by `ModelConfig` (generic
  `num_kv_heads`/`q_per_kv`, optional bias). Replaces unrolled 5-way tail attention.
- **Tests:** single-layer output vs a NumPy transformer reference; batch=1 and batch>1;
  GQA mapping; with and without bias.
- **Exit:** layer parity within tolerance.

### S6 — Manifest + shard loader
- `common/model/model_config.*`, `model_manifest.*` (parse `model-format.md` §7),
  `weight_shard.*` (mmap, size checks, layer range).
- Extend the 0.5B exporter (or add a small writer) to emit the manifest.
- **Tests:** load 0.5B shard; reject bad sizes/unknown version; load only a requested layer
  range.
- **Exit:** manifest round-trips and validates.

### S7 — Embedding + final norm + head + `CpuModel`
- `cpu_runtime.cpp`: `embed_token`, `final_norm_and_head`, `prefill`, `decode`, `generate`
  (greedy), reassembling the `DraftEngine` pipeline generically.
- **Tests:** fixed prompts produce identical tokens to `DraftEngine`; multi-step KV; stop
  tokens; non-finite logits rejected.
- **Exit:** 0.5B generates correct continuation on OMEN (scalar/AVX2).

### S8 — Standalone executable + server adapter
- `littlebit-cpu` exposing `READY/GEN/CHUNK/DONE/QUIT/BYE` (same as `m62_worker`).
- Point a copy/adaptor of `benchmarks/m62/m62_server.py` at it (configurable binary/model,
  no AXCL imports).
- **Tests:** `READY` on start; `GEN` streams `CHUNK`; `DONE` has prompt/decode stats;
  clean `QUIT` → `BYE`; prompt token range validation.
- **Exit:** HTTP `/v1/chat/completions` works against the CPU engine.

### S9 — Pi gate
- Clone/build on a Pi 5 (no AXCL), run S2–S8 tests including NEON parity and end-to-end
  0.5B generation; confirm AXCL target still builds on an AXCL host.
- **Exit:** all acceptance criteria below pass.

### S10 — Benchmark
- Single-Pi 0.5B: prompt tokens/s, decode tokens/s, TTFT, peak RSS, CPU %, temperature.
  Record measured vs estimated separately; do not claim multi-node scaling.

---

## 4. Test plan summary

| Layer | What | Where |
|---|---|---|
| Unit | block quant/dequant, scalar matmul, norm, rope, KV | OMEN + Pi |
| SIMD parity | scalar vs AVX2 / scalar vs NEON | OMEN / Pi |
| Layer | transformer layer vs NumPy, bias/no-bias, GQA | OMEN |
| Model | `CpuModel` tokens == `DraftEngine` for fixed prompts | OMEN + Pi |
| KV | ≥512 steps, positions, reset, bounds | Pi |
| Protocol | `READY/GEN/CHUNK/DONE/QUIT/BYE`, HTTP API | OMEN + Pi |
| Preservation | `littlebit_axcl` still builds; `benchmarks/m62` untouched | OMEN |

---

## 5. Acceptance criteria (from the design doc)

- Builds on Raspberry Pi OS 64-bit **without AXCL** installed.
- Loads and executes a complete supported model (0.5B).
- Generates tokens successfully (autoregressive, multi-step).
- KV cache works across multiple generation steps.
- Existing AXCL functionality still builds and works.
- CPU output numerically validated against a trusted reference (`DraftEngine` parity;
  scalar/AVX2/NEON parity within documented tolerance).

Do **not** proceed to distributed execution until all of the above pass.

---

## 6. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Model artifacts absent | explicit bootstrap step; owner downloads checkpoint |
| NEON not runnable on OMEN | scalar/AVX2 first; NEON validated on Pi at gate |
| Hidden x86/ARM FP differences | explicit tolerance policy; compare tokens, not just logits |
| Breaking AXCL | separate target; `benchmarks/m62` byte-untouched; rebuild each step |
| Constant leakage into "generic" code | single `ModelConfig`; remove `T_*`/`D_*` from new files |
| KV memory at 4K | compute per-layer budget in manifest; document limits |
| Scope creep into spec decoding/batching | explicitly out of Phase 1 |

---

## 7. Out of scope for Phase 1

- Distributed execution, coordinator/worker, transport, placement.
- Speculative decoding, batching, pipeline scheduling.
- GGUF import.
- Any change to `benchmarks/m62/`, `benchmarks/m44c/`, or existing model formats.

---

## 8. Open items

- Raspberry Pi for the gate: `rpi5d` (key auth, needs `git clone` + `apt install cmake`) or
  `rpi5b` (has checkout, password auth). Install steps require approval.
- Optional: install `g++-aarch64-linux-gnu` on OMEN for earlier NEON smoke tests (not a
  substitute for the Pi gate).
