# M63 Report — `Qwen2.5-Coder-7B-Instruct` 8K (`m6` Speculative + KV Prefix-Aliased)

**Date:** 6 December 2026  
**Target:** Raspberry Pi 5 (8 GB, Debian 13 ARM64) + single AX8850 M.2 accelerator (`7,040 MiB` CMM, AXCL `3.6.4`)  
**Source checkpoint:** `checkpoints/m31_qwen7b_rtn_int4` (`Qwen/Qwen2.5-Coder-7B-Instruct`, GPTQ S4 `group_size=128`)

## 1. Architecture & Compilation

Unlike the `M44C` `2K` deployment (which fits both the 7B target and `0.5B` NPU draft inside CMM with `kv_cache_len=2047` and `prefill_len=4`), **M63** expands the 7B target KV cache to **`8,191` tokens (8K)** using native C++ KV prefix-aliasing (`m6`, `k=5`) and moves the **`0.5B` draft onto the Pi 5 Cortex-A76 CPU** (`models/cpu_draft_05b_int4/`, `0 MiB` NPU CMM):

- **NPU Target (`compiled/m63_7b_28l_m6_ctx8192/`):**
  - `28` decoder layers (`qwen2_p6_l0..l27_together.axmodel`) + `qwen2_post.axmodel` (`567 MiB`)
  - Pulsar2 flags: `--hidden_state_type bf16 --weight_type s4 --post_weight_type s8 --kv_cache_len 8191 --prefill_len 6 --last_kv_cache_len 512 --last_kv_cache_len 2048 --last_kv_cache_len 4096 --last_kv_cache_len 8128 --chip AX650 --parallel 2 --check_level 0`
  - OMEN build (`run_m63_full_build.sh`): `3h 57m 06s` total (`28/28` decode layers `3:39:35`, `qwen2_post` `0:09:19`, `rc=0`), `948` RAM samples with peak `25,661 MiB` used / `6,006 MiB` minimum available out of `31,668 MiB`.
- **CPU Draft:** `24`-layer NEON INT4 `Qwen2.5-Coder-0.5B-Instruct` (`models/cpu_draft_05b_int4/`, `MAX_POS=8192`, `0 MiB` NPU CMM).

## 2. Pre-Flight 2-Layer Pi Probe (`pi_probe_7b_8k_m6.log`)

Before launching the 4-hour full compile, a 2-layer `8K m6` probe (`test_7b_8k_probe.cpp`) was verified on the Pi:
- **CMM per layer:** `160.000 MiB/layer` (`proj_28l_plus_550M_head = 5,048.000 MiB`)
- **KV aliasing vs sequential (`TEST_A`):** `rel_l2(out/k/v) = 0.013/0.001/0.007` (`cap=512, 2048`) and `0.011/0.000/0.006` (`cap=4096, 8128`)
- **Poisoned `±2.0` suffix isolation (`TEST_B`):** `nonzero_suffix_bit_diffs=0 prefix_immutable_diffs=0 status=PASS`
- **Median per-layer latency (`exec` / `exec+commit`):** `6.424 / 6.730 ms` (`512`), `10.051 / 10.343 ms` (`2048`), `14.875 / 15.177 ms` (`4096`), `24.355 / 24.648 ms` (`8128`)

## 3. Full 28-Layer Pi Benchmark (`pi_m63_7b_8k_bench.log`)

Measured on `native_7b_m6_8k --benchmark` (`qwen2_p6_l0..l27_together.axmodel` + matching S8 `qwen2_post.axmodel` from `m31`):

- **Measured Accelerator CMM:** `idle=18 MiB` $\to$ `loaded=4,608 MiB` $\to$ **`aliased=5,066 MiB / 7,040 MiB`** (`1,974 MiB` spare; `caps=[8191, 0, 512, 2048, 4096, 8128]`). Post-run cleanup: `18 MiB / 7,040 MiB`, `52°C`, `throttled=0x0`.
- **Correctness Gates:** `SPEC_EQ_GREEDY=PASS` (`17` tokens exact match vs `b=1` greedy `3.518 tok/s` baseline), `RESET_REPRO=PASS`.
- **5-Prompt Coding Suite (`m60b_traces.txt`, `227` prompt tokens, `454` visible generated tokens):**
  - `p1`: `39` prompt $\to$ `17` tok, `16.828 tok/s` prefill, `10.789 tok/s` decode (`15/15 = 100.0%` acc)
  - `p2`: `44` prompt $\to$ `88` tok, `19.505 tok/s` prefill, `10.842 tok/s` decode (`74/75 = 98.7%` acc)
  - `p3`: `50` prompt $\to$ `41` tok, `19.734 tok/s` prefill, `8.529 tok/s` decode (`32/50 = 64.0%` acc)
  - `p4`: `51` prompt $\to$ `52` tok, `17.908 tok/s` prefill, `10.096 tok/s` decode (`43/50 = 86.0%` acc)
  - `p5`: `43` prompt $\to$ `256` tok, `21.085 tok/s` prefill, `9.744 tok/s` decode (`205/255 = 80.4%` acc)
  - **Aggregate:** **`9.886 tok/s` decode** (`2.81×` speedup over `3.518 tok/s` greedy; `82.921%` acceptance, `5.101` visible tok/cycle), **`18.926 tok/s` end-to-end prefill** (`23.47 tok/s` target NPU prefill alone).
  - **Average cycle (`515.976 ms`):** `npu=182.018 ms`, `commit=7.587 ms`, `head=140.735 ms` (`5.101` rows avg), `draft=185.634 ms`.
- **Long-Context Scaling (`LONG_CTX`, `limit=96`):**
  - `512` tokens: **`22.704 tok/s` prefill** (`16.616 s` NPU target), **`8.037 tok/s` decode** (`85.333%` acc)
  - `2,048` tokens: **`15.668 tok/s` prefill** (`91.075 s` NPU target), **`6.626 tok/s` decode** (`100.000%` acc)

## 4. 8K Long-Context Needle-in-a-Haystack (`pi_m63_8k_needle.log`)

Ran `test_8k_needle.py --target-tokens 4500` crossing all four KV-alias buckets (`0 -> 512 -> 2048 -> 4096 -> 8128` in `group=5`):
- **Prompt length:** `4,525` tokens (`DEPLOY_KEY = 'COBALT-FALCON-9472'` near start of Python codebase haystack)
- **Measured throughput:** **`10.390 tok/s` end-to-end prefill** (`435.534 s` total / `285.449 s` NPU target = `15.85 tok/s`), **`4.195 tok/s` decode** (`11` visible tokens, `2` cycles, `10/10 = 100.000%` draft acceptance)
- **Result:** `DECODED_REPLY='COBALT-FALCON-9472'`, **`NEEDLE_PASS=YES`**, post-run `18 MiB` idle CMM, `46°C`, `throttled=0x0`.
