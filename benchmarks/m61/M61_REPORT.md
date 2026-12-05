# M61 Report — 2-Layer `parallel 2` Probes (`2K m4`, `4K m4`, `2K m6`) & Full-Build Recommendation

Date: 2026-12-05
Build host: OMEN (`littlebit-pulsar2-v7`, `--parallel 2`, `unset FLOAT_MATMUL_USE_CONV_EU`)
Test hardware: Raspberry Pi 5 (`stevef@192.168.1.60`, 4× Cortex-A76, 7.9 GiB RAM) + AX8850 (`7,040 MiB` CMM, AXCL 3.6.4).

> **Scope note:** All M61 builds used the 2-layer probe checkpoint ([make_2layer_probe.py](file:///home/stevef/dev/littlebit.axcl/benchmarks/m61/make_2layer_probe.py), `vocab_size=256`). **Measured** build/Pi metrics and **estimated** full 48-layer projections are separated explicitly below.

---

## 1. OMEN Build Measurements (`--parallel 2`)

Minimum OMEN available RAM across all three sequential builds (`benchmarks/m61/resources.log`): **`9,529 MiB` (`9.31 GiB`)** out of `31,668 MiB` — zero OOM pressure.

| Probe | Flags (`kv_cache_len`, `prefill_len`, `last_kv`) | Layer Compile | Total w/ Check | `.axmodel` / layer | Log |
|---|---|---:|---:|---:|---|
| **Probe A (`2K m4`)** | `2047`, `p4`, `512 / 1920` | `16m 47s` | `19m 49s` | `162,262,659` B | [build_2l_m4_ctx2048.log](file:///home/stevef/dev/littlebit.axcl/benchmarks/m61/build_2l_m4_ctx2048.log) |
| **Probe B (`4K m4`)** | `4095`, `p4`, `512 / 2048 / 3968` | `20m 59s` | `24m 08s` | `166,555,027` B | [build_2l_m4_ctx4096.log](file:///home/stevef/dev/littlebit.axcl/benchmarks/m61/build_2l_m4_ctx4096.log) |
| **Probe C (`2K m6`)** | `2047`, `p6`, `512 / 1920` | **`16m 24s`** | **`19m 24s`** | **`162,127,995` B** | [build_2l_m6_ctx2048.log](file:///home/stevef/dev/littlebit.axcl/benchmarks/m61/build_2l_m6_ctx2048.log) |

---

## 2. Measured Pi 5 + AX8850 Probe Results

All runs started and finished cleanly at **`18 MiB`** idle CMM (`45–47°C`, `vcgencmd get_throttled=0x50000` historical only), with `finite=PASS` across every group.

| Metric (measured on Pi) | Probe A (`2K m4`) | Probe B (`4K m4`) | Probe C (`2K m6`) |
|---|---:|---:|---:|
| Log | [pi_2l_m4_ctx2048_v2.log](file:///home/stevef/dev/littlebit.axcl/benchmarks/m61/pi_2l_m4_ctx2048_v2.log) | [pi_2l_m4_ctx4096.log](file:///home/stevef/dev/littlebit.axcl/benchmarks/m61/pi_2l_m4_ctx4096.log) | [pi_2l_m6_ctx2048.log](file:///home/stevef/dev/littlebit.axcl/benchmarks/m61/pi_2l_m6_ctx2048.log) |
| Model load CMM / layer | `156.0 MiB` | `160.0 MiB` | `155.5 MiB` |
| **Post-IO CMM / layer (all groups)** | **`173.50 MiB`** (`4` groups) | **`202.00 MiB`** (`5` groups) | **`173.50 MiB`** (`4` groups) |
| Max safe NPU layers (`7,040 MiB`, unaliased) | **`39 NPU + 9 CPU`** (`6,785 MiB`) | **`33 NPU + 15 CPU`** (`6,684 MiB`) | **`39 NPU + 9 CPU`** (`6,785 MiB`) |
| `group 0` (`w=1`) exec / D2D | `9.110 / 9.380 ms` | `10.137 / 10.428 ms` | `9.101 / 9.376 ms` |
| `group 1` (`cap=0`) exec / D2D | `8.601 / 8.909 ms` | `8.612 / 8.898 ms` | `8.599 / 8.888 ms` |
| **`cap=512` exec / full-512 D2D** | **`8.775 / 9.964 ms`** | **`8.767 / 9.951 ms`** | **`9.350 / 10.907 ms`** |
| `cap=1920` or `2048` exec / full D2D | `11.783 / 14.616 ms` | `12.063 / 15.011 ms` | `13.927 / 16.733 ms` |
| `cap=3968` exec / full D2D | — | `17.112 / 22.286 ms` | — |
| `cap=512` consistency (`output / K / V` rel L2) | **`0.000 / 0.000 / 0.000`** | `0.008 / 0.001 / 0.013` | **`0.000 / 0.000 / 0.000`** |

---

## 3. Measured Pi 5 Batch-6 NEON CPU Tail & Head (`tail_batch6_neon.log`)

- **Source & log:** [bench_tail_batch6_neon_attn.cpp](file:///home/stevef/dev/littlebit.axcl/benchmarks/m61/bench_tail_batch6_neon_attn.cpp), [tail_batch6_neon.log](file:///home/stevef/dev/littlebit.axcl/benchmarks/m61/tail_batch6_neon.log)
- **Self-test gate:** `layer42 pos=64 max_abs_diff=0`, `layer42 pos=512 max_abs_diff=0`, `head max_abs_diff=0`.

| `pos` | Tail-6 Batch-6 (`ms`) | `ms/tok` | Attention (`ms`) | Linear Extrap `9L / 10L / 15L` (`ms`) |
|---:|---:|---:|---:|---|
| 64 | `165.502` | `27.584` | `1.275` | **`248.253`** / `275.837` / `413.755` |
| 512 | `244.650` | `40.775` | `12.878` | `366.976` / `407.751` / `611.625` |
| 1024 | **`231.265`** | **`38.544`** | `21.750` | **`346.897`** / `385.442` / `578.163` |
| 2048 | `258.865` | `43.144` | `43.698` | `388.297` / `431.441` / `647.163` |

- **`Head_b6` (`5120 → 152064`, 6 rows):** **`104.823 ms`** (`17.470 ms/tok`). *(Note: `Head_b4` was `55.861 ms` = `13.965 ms/tok`; splitting 6 rows or early-stopping at the first rejection leaves room to shave ~10–20 ms.)*

---

## 4. Updated End-to-End Cycle Comparison (ESTIMATED from Measured Components)

Combining **measured M61 NPU**, **measured M60B/M61 CPU tail + head**, and **measured M60B 0.5B INT4 CPU draft & acceptance** (`m4 = 3.630 vis/cyc`, `106.5 ms` draft; `m6 = 5.338 vis/cyc`, `161.9 ms` draft):

| Option | Split (NPU + CPU) | Context | `pos=64` (exact-`pos` D2D) | `pos=512` (`cap=512` full D2D) | `pos=1024` (`cap=1920` full D2D) |
|---|---|---|---:|---:|---:|
| `2K m4` | `39 + 9` (`6,785 MiB` CMM) | `2,047` | `~707 ms` → **`~5.13 tok/s`** | `~786 ms` → **`~4.62 tok/s`** | `~1,002 ms` → **`~3.62 tok/s`** |
| `4K m4` | `33 + 15` (`6,684 MiB` CMM) | `4,095` | `~765 ms` → **`~4.75 tok/s`** | `~882 ms` → **`~4.12 tok/s`** | `~1,132 ms` → **`~3.21 tok/s`** |
| **`2K m6`** | **`39 + 9` (`6,785 MiB` CMM)** | **`2,047`** | `~886 ms` → **`~6.03 tok/s`** | `~1,039–1,059 ms` → **`~5.04–5.14 tok/s`** | `~1,266 ms` → **`~4.22 tok/s`** |

---

## 5. Final Recommendation (Awaiting Approval to Build)

**Winner: `2K m6` (`39 NPU layers + 9 CPU INT4 layers + CPU INT4 head + Pi 5 CPU 0.5B INT4 draft`).**

- **Why:** Same `173.50 MiB/layer` CMM footprint and faster compile (`16m 24s` per 2 layers) as `2K m4`, identical **`0.000`** relative L2 consistency at `cap=512`, **`~5.0–6.0 tok/s` projected** up to 512 tokens and **`~4.2+ tok/s`** up to 1,920 tokens (plus ~`9–10 tok/s` chunked-6 prompt prefill across the whole 2K window).
- **Exact proposed build spec on OMEN:**
  - Slice layers `0..38` (`39` layers, `vocab_size=256`) from `checkpoints/Qwen2.5-Coder-14B-Instruct`
  - Compile with `littlebit-pulsar2-v7` at **`--parallel 2`**, `unset FLOAT_MATMUL_USE_CONV_EU`, `--kv_cache_len 2047 --prefill_len 6 --last_kv_cache_len 512 --last_kv_cache_len 1920 --chip AX650 --check_level 0`
  - Export CPU tail layers `39..47` (`9` layers) into `models/cpu_layers_int4_39_47/` (~15 seconds in C++)
  - Estimated OMEN build time: **`~5.3–5.5 hours`** (`19.5 × 16m 24s` + check), finishing before ~`21:30` if started now.
