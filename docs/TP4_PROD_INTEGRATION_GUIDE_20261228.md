# TP-4 Production Integration Guide & Patch Summary

**Patch file:** [tp4_prod_integration_20261228.patch](file:///home/stevef/dev/littlebit.axcl/patches/tp4_prod_integration_20261228.patch)  
**Target base:** `distributed_cpu` (`783e33b`) — verified clean with `git apply --check` (`5 files changed, 840 insertions(+), 26 deletions(-)`).  
**Status:** Prepared for review only. **`distributed_cpu` and all existing production binaries on the 4 Raspberry Pi 5 nodes remain untouched.** Experimental branch `exp/speed-opt-20261228` and all raw results are preserved intact.

---

## 1. File-by-File Change Summary

| File | Action | Purpose & Default-Safety |
| :--- | :---: | :--- |
| `backends/arm_cpu/multiseq_step_hybrid_int4.cpp` | **New** (`+311`) | Exact-parity Hybrid INT4 NEON multi-token kernel: preserves the exact original lean `b=1` and `b=2` tiles (`ck_diff = 0.00e+00`) and dispatches `b = 3, 4, 5, 8` to block-major packed, vectorized, non-FMA NEON tiles (`vaddq_f32`/`vmulq_f32`, compiled with `-ffp-contract=off`). Eliminates the `b=5` (`4+1`) double-weight-stream cliff and guarantees exact parity. |
| `CMakeLists.txt` | **Modified** (`+7`) | Adds opt-in `LITTLEBIT_HYBRID_INT4` option (**default `OFF`**) and sets `COMPILE_OPTIONS "-ffp-contract=off"` on `multiseq_step_hybrid_int4.cpp`. |
| `distributed/tp/tp_daemon_prefixcache_20261214.cpp` | **Modified** (`+360/-19`) | Adds two **opt-in, default-OFF** features while preserving `prefill_chunk=8`, `max_batch_tokens=8`, prefix-caching, and the exact inter-rank wire protocol: (1) **Workload-aware `draft05b` speculative decoding** (`--draft-k` / `LITTLEBIT_DRAFT_K`: default `0`; `auto` → `7B: K=2`, `14B: K=3`; active strictly when `active.size() == 1` in decode phase, bypassing cleanly to SRPF continuous batching when `active.size() >= 2` with exact KV rollback/commit and live `spec ↔ CB` transitions); (2) **Independent `--kv-mode f32|q8_gqa`** (`LITTLEBIT_KV_MODE`, default `f32`; opt-in `q8_gqa` INT8 SDOT Flash-Decoding). |
| `scripts/start_tp4_server.sh` | **Modified** (`+19/-5`) | Passes optional `LITTLEBIT_DRAFT_K`, `LITTLEBIT_DRAFT_MODEL_DIR`, and `LITTLEBIT_KV_MODE` env vars (all **default OFF**) while leaving `prefill_chunk=8`, `max_batch_tokens=8`, `max_slots=4`, and `CACHE_MIB` unchanged. |
| `tests/test_tp4_prod_integration_parity.py` | **New** (`+145`) | Automated exact-parity regression suite checking `K=0` hybrid vs original, `7B K=2` & `14B K=3` same-build parity (`p0` & `long`), live staggered `spec ↔ CB` transition parity, opt-in `q8_gqa` `p0` parity, and `throttled=0x0` health. |

---

## 2. Build & Staged Deployment Instructions (Do Not Run Until Approved)

### Step A — Apply Patch on a Review Branch
```bash
git checkout -b integrate/tp4-speed-opt distributed_cpu
git apply --check patches/tp4_prod_integration_20261228.patch
git apply patches/tp4_prod_integration_20261228.patch
```

### Step B — Build Side-by-Side Candidate Binary on `rpi58` (ARM64 Cortex-A76)
Keep the existing `tp-daemon-prefixcache` binary untouched; compile into a side-by-side binary `tp-daemon-prefixcache-cand`:
```bash
scp distributed/tp/tp_daemon_prefixcache_20261214.cpp \
    backends/arm_cpu/multiseq_step_hybrid_int4.cpp \
    pi@192.168.10.3:~/dev/littlebit.axcl/multiseq-build-20261213/

ssh pi@192.168.10.3 'cd ~/dev/littlebit.axcl/multiseq-build-20261213 && \
  COMMON="backends/arm_cpu/model.cpp backends/arm_cpu/ops.cpp backends/arm_cpu/layer_weights.cpp backends/arm_cpu/transformer.cpp backends/arm_cpu/quantized_matmul.cpp backends/arm_cpu/neon_matmul.cpp backends/arm_cpu/scalar_matmul.cpp common/distributed/socket.cpp common/quantization/quant_block.cpp" && \
  g++ -O3 -ffp-contract=off -std=c++17 -mcpu=cortex-a76 -fopenmp -I. \
      -c multiseq_step_hybrid_int4.cpp -o multiseq_step_hybrid_int4.o && \
  g++ -O3 -std=c++17 -mcpu=cortex-a76 -fopenmp -I. \
      tp_daemon_prefixcache_20261214.cpp multiseq_step_hybrid_int4.o $COMMON \
      -lpthread -o tp-daemon-prefixcache-cand'
```

### Step C — Stage Candidate Binary to All 4 Pi 5 Nodes (Without Overwriting Production)
```bash
for tgt in "stevef@192.168.10.6" "pi@192.168.10.4" "pi@192.168.10.2"; do
  ssh pi@192.168.10.3 "cat ~/dev/littlebit.axcl/multiseq-build-20261213/tp-daemon-prefixcache-cand" \
    | ssh "$tgt" "cat > ~/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon-prefixcache-cand && chmod +x ~/dev/littlebit.axcl/multiseq-bin-20261213/tp-daemon-prefixcache-cand"
done
```

### Step D — Runtime Activation Flags (Once Accepted)
- **Default (unchanged baseline):**
  `./scripts/start_tp4_server.sh 14b`
- **Recommended production speed profile (Hybrid INT4 + Workload-Aware `draft05b`):**
  ```bash
  LITTLEBIT_DRAFT_K=auto \
  LITTLEBIT_DRAFT_MODEL_DIR=/home/stevef/dev/littlebit.axcl/models/cpu_draft_05b_int4 \
  ./scripts/start_tp4_server.sh 14b
  ```
  *(Resolves automatically to `K=2` for 7B and `K=3` for 14B; activates only when `active_slots == 1`.)*
- **Opt-in experimental Q8 GQA KV-cache (4K–8K contexts only, pending HumanEval/needle gate):**
  ```bash
  LITTLEBIT_KV_MODE=q8_gqa ./scripts/start_tp4_server.sh 14b
  ```

---

## 3. Exact-Parity Regression Tests

Run against the staged binaries on both 7B and 14B before promoting:
```bash
python3 tests/test_tp4_prod_integration_parity.py --model 7b
python3 tests/test_tp4_prod_integration_parity.py --model 14b
```
Acceptance gates verified by the script:
1. `Hybrid K=0` vs original production binary (`p0`): **`EXACT 32/32`**
2. `draft05b` (`7B: K=2`, `14B: K=3`) vs same-build `K=0` (`p0` & `long`): **`EXACT 64/64`**
3. Live staggered `spec ↔ CB` transition (`conc=2`, `4s`/`8s` delay): **`EXACT 48/48 ×2`**
4. Opt-in `Q8 GQA` vs baseline (`p0`): **`EXACT 32/32`**
5. All 4 Pi 5 nodes report `throttled=0x0`

---

## 4. Rollback Instructions

1. **Instant runtime rollback (zero rebuild):** unset `LITTLEBIT_DRAFT_K`, `LITTLEBIT_DRAFT_MODEL_DIR`, and `LITTLEBIT_KV_MODE` (all default to `0` / `f32`) and restart via `./scripts/start_tp4_server.sh <7b|14b>`.
2. **Binary rollback (if candidate was promoted):** keep the original `tp-daemon-prefixcache` backed up as `tp-daemon-prefixcache.orig-20261214` on all 4 Pis and restore via `mv tp-daemon-prefixcache.orig-20261214 tp-daemon-prefixcache`.
3. **Git rollback:** `git checkout distributed_cpu` (or `git apply -R patches/tp4_prod_integration_20261228.patch`).

---

## 5. Measured Benchmark Comparison vs Original Production Binaries

From [TP4_SPEED_OPTIMISATION_REPORT_20261228.md](file:///home/stevef/dev/littlebit.axcl/docs/TP4_SPEED_OPTIMISATION_REPORT_20261228.md) and [exp_combined_3opt_20261228.json](file:///home/stevef/dev/littlebit.axcl/results/exp_combined_3opt_20261228.json) (`prefill_chunk=8, max_batch_tokens=8`, `throttled=0x0`):

| Model | Metric | Original Production Baseline | **Hybrid INT4 + `draft05b`** *(Recommended)* | **All 3 Combined** *(w/ opt-in Q8 GQA)* | Exact Parity |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **7B** | 1-Req Decode (`p0`) | `5.526 tok/s` (`5-rep K=0: 5.397`) | **`6.912 tok/s`** (`K=2`, `+28.1%`) / `7.052` (`K=4`) | **`6.934 tok/s`** (`+25.5%`) | **`EXACT`** |
| **7B** | TTFT (`p0`) | `2,214 ms` | **`1,680–1,777 ms`** (`-20% to -24%`) | **`1,566 ms`** (`-29.3%`) | **`EXACT`** |
| **7B** | 4-Req Aggregate | `7.437 tok/s` | **`7.962 tok/s`** (`+7.1%`) | **`8.133 tok/s`** (`+9.4%`) | **`EXACT`** |
| **7B** | 8K-Ctx Decode | `4.280 tok/s` (`40.0 ms` attn) | `4.381 tok/s` (`36.3 ms` attn) | **`4.659 tok/s`** (`+8.9%`, `-56 MiB` RSS) | **`EXACT`** |
| **14B** | 1-Req Decode (`p0`) | `2.829 tok/s` (`5-rep K=0: 2.704`) | **`4.530 tok/s`** (`K=3`, **`+60.1%`**; `5-rep: 4.442`) | **`4.580 tok/s`** (**`+61.9%`**) | **`EXACT`** |
| **14B** | TTFT (`p0`) | `4,160 ms` | **`3,370 ms`** (**`-19.0%`**) | **`3,438 ms`** (`-17.4%`) | **`EXACT`** |
| **14B** | 4-Req Aggregate | `3.709 tok/s` | **`4.193 tok/s`** (**`+13.0%`**) | `3.708 tok/s` | **`EXACT`** |
| **14B** | 8K-Ctx Decode | `1.886 tok/s` (`119.0 ms` attn) | `1.935 tok/s` (`112.6 ms` attn) | **`2.298 tok/s`** (**`+21.8%`**, `68.0 ms` attn, **`-187 MiB` RSS**) | **`EXACT`** |
| **7B / 14B** | Live `spec ↔ CB` Transition | `5.904` / `3.021 tok/s` | **`6.414` (`+8.6%`) / `3.523` (`+16.6%`)** | — | **`EXACT`** |
| **7B / 14B** | Rank-0 Draft RSS Cost | `0 MiB` | **`+325–331 MiB`** (rank 0 only; `0 MiB` ranks 1–3) | `+325–331 MiB` (offset by `-56 / -187 MiB` at 8K) | — |
