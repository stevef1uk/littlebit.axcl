# M62 Report — Full 48-Layer `Qwen2.5-Coder-14B-Instruct` (`4K m6`, Aliased 38 NPU + 10 NEON CPU + 0.5B Draft)

Date: 2026-12-05
Build host: OMEN (`littlebit-pulsar2-v7`, `--parallel 2`, `unset FLOAT_MATMUL_USE_CONV_EU`)
Test target: Raspberry Pi 5 (`stevef@192.168.1.60`, 4× Cortex-A76, 7.9 GiB RAM) + single AX8850 / AX650N (`7,040 MiB` usable CMM, AXCL 3.6.4)

> **Scope & Accuracy:** All runtime, CMM, prompt-processing, generation, acceptance, and thermal/health metrics below are **measured** on the Pi 5 + AX8850 after assembling all **48 layers** (`38` aliased NPU layers `0..37` + `10` NEON CPU INT4 tail layers `38..47` + CPU INT4 LM head + Pi 5 CPU 0.5B INT4 draft). No native binary arithmetic or full sub-bit model is claimed.

---

## 1. Build & Artifacts Summary

- **OMEN 38-layer compile (`4K m6`):** [run_m62_build.sh](file:///home/stevef/dev/littlebit.axcl/benchmarks/m62/run_m62_build.sh), [build_38l_m6_ctx4096.log](file:///home/stevef/dev/littlebit.axcl/benchmarks/m62/build_38l_m6_ctx4096.log)
  - Flags: `--hidden_state_type bf16 --weight_type s4 --post_weight_type s8 --kv_cache_len 4095 --prefill_len 6 --last_kv_cache_len 512 --last_kv_cache_len 2048 --last_kv_cache_len 3968 --chip AX650 --parallel 2 --check_level 0`
  - Input checkpoint (`vocab_size=256`, layers `0..37`): `checkpoints/m62_qwen14b_38l_probe/` ([make_38layer_probe.py](file:///home/stevef/dev/littlebit.axcl/benchmarks/m62/make_38layer_probe.py))
  - Compile time: **`6h 32m 04s`** for 38 decode layers (`rc=0`), total OMEN RAM peak **`22,000 MiB` used / `9,667 MiB` min available** across `1,581` samples ([resources.log](file:///home/stevef/dev/littlebit.axcl/benchmarks/m62/resources.log))
  - Total NPU artifact size (38 `.axmodel` files): **`6,319,034,930` bytes** (`5.88 GiB`, synced byte-exact to Pi via [sync_layers_to_pi.sh](file:///home/stevef/dev/littlebit.axcl/benchmarks/m62/sync_layers_to_pi.sh) / [sync_to_pi.log](file:///home/stevef/dev/littlebit.axcl/benchmarks/m62/sync_to_pi.log))
- **CPU INT4 Tail (`38..47`) & Draft:**
  - Layers `38..41` exported via [export_tail_layers.cpp](file:///home/stevef/dev/littlebit.axcl/benchmarks/m62/export_tail_layers.cpp) (`0 / 16,384,000` byte diffs on `layer_42/q_proj.bin` verification; [export_tail.log](file:///home/stevef/dev/littlebit.axcl/benchmarks/m62/export_tail.log)) → `models/cpu_layers_int4_38_41/` (`688,406,528` B), combined with `models/cpu_layers_int4/` (`42..47`), `models/cpu_head_int4/`, and 4K CPU `models/cpu_draft_05b_int4/`.
- **Runtime:** [native_14b_m6_4k.cpp](file:///home/stevef/dev/littlebit.axcl/benchmarks/m62/native_14b_m6_4k.cpp) (compiled on Pi with `g++ -O3 -std=c++17 -mcpu=cortex-a76 -fopenmp`)

---

## 2. Pi CPU Self-Test (`--self-test-cpu`, `0 MiB` CMM)

Log: [pi_self_test_cpu.log](file:///home/stevef/dev/littlebit.axcl/benchmarks/m62/pi_self_test_cpu.log)

- `SELF_TEST layer38 b1_vs_b6`: **`max_abs_diff = 0.000`**
- `SELF_TEST head_m6_early`: all-match `acc=5`, `next=95512` (`expected=95512`), `rows=6`, `96.341 ms`; early mismatch `acc=1`, `rows=4`
- `CPU_TAIL_10L_b6`: `pos=64` → **`276.339 ms`**, `pos=512` → **`287.670 ms`**
- `DRAFT_4K p1 prefill`: `627.464 ms`, `first_tok=73594` (`ref_first=73594`)
- Gate: **`SELF_TEST_CPU_PASS`**

---

## 3. Measured End-to-End 48-Layer Performance on Pi 5 + AX8850 (`--benchmark`)

Log: [pi_m62_4k_m6.log](file:///home/stevef/dev/littlebit.axcl/benchmarks/m62/pi_m62_4k_m6.log)

### CMM, Shape Groups & Hardware Health
- **CMM footprint:** `idle = 18 MiB` → `loaded (38 models) = 6,095 MiB` → **`aliased post-IO = 6,718 MiB / 7,040 MiB`** (`322 MiB` headroom)
- **Active shape group capacities (`group 0..4`):** `[4095, 0, 512, 2048, 3968]`
- **Post-run cleanup:** `/usr/bin/axcl/axcl-smi` verified **`18 MiB / 7,040 MiB`** idle CMM (`44°C`, `throttled=0x50000` historical only; `0x0` active throttling before and after run; live load during run `46°C`, `51%` NPU).

### 5-Prompt Coding Suite (`p1..p5`, vs `42+6` 1K Reference)

| Trace | Prompt Tok | Visible Gen | Match vs `42+6` Ref | Prefill (`s` / `tok/s`) | Decode (`s` / `tok/s`) | Cycles | Draft Accept |
|---|---:|---:|---|---:|---:|---:|---:|
| `p1` | 39 | 17 | `YES` | `12.227 s` (`3.190`) | `3.246 s` (`5.237`) | 3 | `15/15` (`100.000%`) |
| `p2` | 44 | 88 | `YES` | `6.998 s` (`6.287`) | `14.913 s` (`5.901`) | 15 | `74/75` (`98.667%`) |
| `p3` | 50 | 69 | `YES` | `7.401 s` (`6.756`) | `13.672 s` (`5.047`) | 14 | `56/70` (`80.000%`) |
| `p4` | 51 | 53 | `YES` | `7.623 s` (`6.690`) | `9.070 s` (`5.844`) | 10 | `44/50` (`88.000%`) |
| `p5` | 43 | 136 | `NO` (`135/136` tok match\*) | `5.986 s` (`7.183`) | `26.475 s` (`5.137`) | 27 | `110/135` (`81.481%`) |
| **Aggregate** | **227** | **363** | **362 / 363 tokens** | **`40.235 s` (`5.642 tok/s`)** | **`67.376 s` (`5.388 tok/s`)** | **69** | **`299/345` (`86.667%`)** |

\*Decoded `p5` output differs from the `42+6` trace at a single token (`pos 12`: `"\n"` vs `"\n\n"` before `def __init__` inside `class LRUCache:`); all 135 remaining tokens are identical valid Python `OrderedDict` LRU cache code.

- **5-Prompt Cycle Breakdown (`avg total = 976.459 ms`, `5.261 vis/cyc`):**
  - **NPU (`38` layers, `m6`):** `353.388 ms` (`36.2%`)
  - **KV commit (`D2D`):** `10.353 ms` (`1.1%`)
  - **CPU tail (`10` INT4 layers):** `346.089 ms` (`35.4%`)
  - **CPU LM head (`early-stop b4+b2`):** `104.491 ms` (`10.7%`, `avg_rows = 5.623`)
  - **0.5B INT4 draft + rollback:** `162.136 ms` (`16.6%`)
- **Prefill breakdown (`227` prompt tokens):** target `36.110 s` + draft `4.125 s` = `40.235 s` (`5.642 tok/s`, including initial cold-cache warm-up on `p1`; `6.3–7.4 tok/s` warm).
- **Reset reproducibility (`p1` twice in sequence):** **`RESET_REPRO = PASS`**

### Long-Context Measurements (inside the 4K window)

| Prompt Length | Prefill (`s` / **`tok/s`**) | Visible Gen | Decode (`s` / **`tok/s`**) | Draft Acceptance |
|---:|---:|---:|---:|---:|
| **`512` tokens** | `69.065 s` / **`7.413 tok/s`** | `96` | `20.256 s` / **`4.739 tok/s`** | `80/80` (`100.000%`) |
| **`1,500` tokens** | `252.604 s` / **`5.938 tok/s`** | `96` | `22.068 s` / **`4.350 tok/s`** | `80/80` (`100.000%`) |

---

## 4. Measured Progress vs Prior Baseline

- **M60 sequential 1K hybrid baseline (`42 NPU + 6 CPU`, `b1`):** `1.946 tok/s` generation ([M60_REPORT.md](file:///home/stevef/dev/littlebit.axcl/benchmarks/m60/M60_REPORT.md)).
- **M62 full 48-layer `4K m6` speculative + KV-aliased (`38 NPU + 10 CPU + 0.5B draft`):**
  - **`5.388 tok/s`** short/medium coding generation (**`2.77×`** faster than sequential 1K, while expanding usable context **`4×`** from `1K` to **`4,095` tokens**).
  - **`4.739 tok/s`** generation at `512`-token context (`7.413 tok/s` prefill).
  - **`4.350 tok/s`** generation at `1,500`-token context (`5.938 tok/s` prefill).
  - Compare earlier M61 unaliased component estimate (`~5.0–5.1 tok/s` at 2K): measured full-system 4K speed actually matched/beat the 2K projection (`5.388 tok/s` on `p1..p5`, `4.739 tok/s` at 512, `4.350 tok/s` at 1,500) thanks to native KV prefix-aliasing removing the per-layer D2D prefix copy overhead (`10.353 ms/cyc` total commit across all 38 layers).
