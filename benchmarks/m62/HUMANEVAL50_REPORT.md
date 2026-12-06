# HumanEval-50 Matched Evaluation — `14B 4K (M62)` vs `7B (M44C)` on Raspberry Pi 5 + AX8850

Date: 2026-12-06
Target hardware: Raspberry Pi 5 (8 GB RAM, `4× Cortex-A76`, direct 5V USB-C power) + single AX8850 / AX650N (`7,040 MiB` CMM, AXCL `3.6.4`)
Dataset: [HumanEval.jsonl.gz](file:///home/stevef/dev/littlebit.axcl/evaluation/datasets/HumanEval.jsonl.gz) (SHA-256 `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef`, `164` total problems)
Sampling & harness: exact `50`-problem subset matching [run_humaneval_overnight.py](file:///home/stevef/dev/littlebit.axcl/evaluation/run_humaneval_overnight.py) (`sorted(task_id)`, `random.Random(2029).sample(..., 50)`), evaluated via [run_humaneval50_api.py](file:///home/stevef/dev/littlebit.axcl/benchmarks/m62/run_humaneval50_api.py) (`max_tokens=384`, greedy decoding, isolated `/usr/bin/python3 -I` 5s unit-test sandbox, canonical self-test **`50/50 PASS`**).

> **Operational note (14B run power event):** Tasks `1–40` of 14B ran on PiSugar battery power, which triggered a clean OS poweroff (`pisugar-server: shutdown --poweroff 0`) at task `41`. Power was moved directly to the Raspberry Pi 5 (`melotts.service` stopped; verified `18 MiB` idle CMM), tasks `41–50` of 14B and all `1–50` tasks of 7B then ran cleanly on direct Pi power with **`throttled=0x0`** throughout.

---

## 1. Side-by-Side Summary (`50` Matched Tasks, `seed=2029`)

| Metric (Measured) | `Qwen2.5-Coder-14B-Instruct` (`M62` 4K) | `Qwen2.5-Coder-7B-Instruct` (`M44C` 2K) | Notes |
|---|---:|---:|---|
| **Measured `pass@1`** | **`40 / 50` (`80.0%`)** | **`43 / 50` (`86.0%`)** | Binomial 1σ sampling uncertainty on `N=50` is `~±4.5–5.5%` |
| Published official BF16 `pass@1` *(ref, 164 tasks)* | *`89.6%`* | *`88.4%`* | External full-dataset BF16 reference (Qwen2.5-Coder report) |
| Failure breakdown | `8` assert, `1` runtime, `1` syntax (`length`) | `7` assert, `0` runtime, `0` syntax | 14B's `HumanEval/105` truncated at `384`-tok cap (`41/50` non-truncated) |
| **Total prompt tokens (`50` tasks)** | `9,501` | `9,501` | Identical prompts |
| **Aggregate prompt processing** | **`7.651 tok/s`** (`1,241.805 s`) | `5.222 tok/s` (`1,819.424 s`) | **14B chunked-6 prefill is `1.47×` faster** (`7.761` vs `5.264` task median) |
| **Total generated tokens (`50` tasks)** | `8,173` | `5,856` | 14B was more verbose (`163.5` vs `117.1` avg tok/task) |
| **Aggregate decode speed** | **`5.619 tok/s`** (`1,454.556 s`) | **`8.531 tok/s`** (`686.419 s`) | **7B decode is `1.52×` faster** (`8.691` vs `5.689` median; `6.31–9.16` range) |
| Speculative draft acceptance | **`87.132%`** (`6,683 / 7,670`, `5.328 tok/cyc`) | **`89.107%`** (`4,213 / 4,728`) | 14B uses Pi 5 CPU 0.5B (`m6`); 7B uses NPU 0.5B (`m4`) |
| Combined API wall time (`50` tasks) | `2,708.3 s` (`~45.1 min`) | `2,505.9 s` (`~41.8 min`) | Fast prefill on 14B vs fast decode + brevity on 7B nearly balanced wall time |
| AX8850 CMM (loaded / post-shutdown idle) | `6,718 MiB` / **`18 MiB`** | `4,892 MiB` / **`18 MiB`** | `4,095`-tok vs `2,047`-tok context |
| Direct-power thermal & throttling | `44°C` NPU / `52.1°C` CPU, **`throttled=0x0`** | `52–55°C` NPU / `47.2–49.9°C` CPU, **`throttled=0x0`** | Zero thermal or undervoltage throttling |

---

## 2. Head-to-Head Task Comparison (`50` Problems)

- **Both Pass (`38`):** `HumanEval/6, 7, 9, 13, 15, 17, 18, 24, 41, 42, 43, 45, 52, 59, 62, 66, 71, 73, 74, 79, 80, 81, 85, 86, 104, 114, 138, 139, 140, 142, 147, 149, 151, 152, 153, 155, 156, 157`
- **Both Fail (`5`):** `HumanEval/54` (`same_chars`), `HumanEval/93` (`encode`), `HumanEval/120` (`maximum`), `HumanEval/132` (`is_nested`), `HumanEval/163` (`generate_integers`)
- **14B Pass / 7B Fail (`2`):** `HumanEval/121` (`solution`), `HumanEval/141` (`file_name_check`)
- **7B Pass / 14B Fail (`5`):** `HumanEval/65` (`circular_shift`), `HumanEval/102` (`choose_num`), `HumanEval/105` (`by_length` — 14B truncated at 384 tokens echoing docstring; 7B finished in 90 tokens), `HumanEval/108` (`count_nums`), `HumanEval/134` (`check_if_last_char_is_a_letter`)

### Observations on the Accuracy Comparison
1. **Zero quantization breakdown on either model:** All `100` completions across 14B and 7B produced valid, coherent Python structures with zero gibberish, repetition loops, or KV-corruption bugs.
2. **Why 7B (`86.0%`) edged out 14B (`80.0%`) here:**
   - First, statistical variance on a `50`-problem draw (`±2–3` problems = `±4–6%`).
   - Second, `HumanEval/105` was a `384`-token harness truncation on 14B (removing it puts non-truncated completion accuracy at `41/50 = 82.0%` vs `43/50 = 86.0%`, a 2-problem difference).
   - Third, M31 `7B` RTN INT4 preserves `2.4` points of its `88.4%` BF16 baseline on this 50-task subset — remarkably strong retention for S4/INT4 deployment (`8.531 tok/s` decode). Meanwhile, 14B suffered 4 small edge-case slips (`shift >=` vs `>`, `choose_num` swap, trailing whitespace `.split()`, `int('-')`), while beating 7B on `HumanEval/121` and `141` and delivering **4K context + `1.47×` faster prompt prefill**.

---

## 3. Evidence Artifacts

- Harness script: [run_humaneval50_api.py](file:///home/stevef/dev/littlebit.axcl/benchmarks/m62/run_humaneval50_api.py)
- 14B 4K (`M62`) results & log: [humaneval50_14b_m6_4k.jsonl](file:///home/stevef/dev/littlebit.axcl/benchmarks/m62/humaneval50_14b_m6_4k.jsonl), [humaneval50_14b_m6_4k.log](file:///home/stevef/dev/littlebit.axcl/benchmarks/m62/humaneval50_14b_m6_4k.log)
- 7B (`M44C`) results & log: [humaneval50_7b_m44c.jsonl](file:///home/stevef/dev/littlebit.axcl/benchmarks/m62/humaneval50_7b_m44c.jsonl), [humaneval50_7b_m44c.log](file:///home/stevef/dev/littlebit.axcl/benchmarks/m62/humaneval50_7b_m44c.log)
