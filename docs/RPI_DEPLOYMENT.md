# Raspberry Pi deployment — 7B (`M44C`) and 14B 4K (`M62`) services

**Updated 6 December 2026.** Both **`Qwen2.5-Coder-7B-Instruct` (`M44C`)** and **`Qwen2.5-Coder-14B-Instruct` (`M62`, 4K context)** run natively on the single-AX8850 Raspberry Pi 5. The older `0.0310 tok/s` paged 14B runtime (`runtime/qwen14b_paged.py`) and `1.795 tok/s` Python 1K hybrid (`RESULTS_HYBRID_CPU_20261201.md`) remain historical predecessors, superseded for deployment by M44C (7B) and M62 (14B 4K).

## Verified Pi environment

- Raspberry Pi 5, 8 GB RAM (`4× Cortex-A76`, `asimddp`); one M5Stack LLM-8850AI / AX8850 (AXCL reports `AX650N`).
- Debian 13 ARM64, AXCL firmware/driver `3.6.4` and `axclhost` `3.6.5` in reported tests.
- `7,040 MiB` usable accelerator CMM (`18 MiB` idle before/after clean shutdown).
- Native C++ runtimes linked to `/usr/include/axcl` and `/usr/lib/axcl/libaxcl_rt.so`, and system `/usr/bin/python3` (`transformers` for 7B, `tokenizers` for 14B).

> **Mutual exclusion rule:** Run **one** AX8850 model server at a time. Before switching between 7B and 14B, stop the running server cleanly and confirm `/usr/bin/axcl/axcl-smi` reports **`18 MiB / 7040 MiB`**.

---

## Deployment A — `Qwen2.5-Coder-7B-Instruct` (`M44C / M45 / M48`, `:8000`)

- **Model directories on Pi:** `models/m31_qwen7b_m4_ctx2048` (`28` `p4` AXModels + `qwen2_post.axmodel` + BF16 embedding + tokenizer) and `models/qwen_coder_05b_s4_ctx1024` (or optional `models/m45_qwen05b_s4_ctx1024`).
- **CMM footprint:** `4,892 MiB / 7,040 MiB` loaded (`18 MiB` idle post-cleanup).
- **Context & throughput:** `2,047` tokens max (`~512` speculative prefix); `7.774 tok/s` on 177-token M31 reference (`8.024` interactive, `6.073` at 1,007 tokens, `9.525 / 8.006` in M48 tool round trip).

```bash
cd ~/dev/littlebit.axcl
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
scripts/check_environment.sh pi
scripts/build_runtime.sh
scripts/benchmark.sh

# Start OpenAI API (use M44C_API_KEY on LAN):
umask 077
if [ ! -e ~/.m44c_api.env ]; then
  printf 'export M44C_API_KEY=%q\n' "$(openssl rand -hex 24)" > ~/.m44c_api.env
fi
scripts/start_server.sh --host 0.0.0.0 --port 8000
```

See [benchmarks/m44c/README.md](../benchmarks/m44c/README.md) for full details.

---

## Deployment B — `Qwen2.5-Coder-14B-Instruct` (`M62`, 4K context, `:8080`)

- **Model directories on Pi:**
  - `models/m62_14b_38l_m6_ctx4096` (`qwen2_p6_l0_together.axmodel` … `l37`, `6,319,034,930` B total)
  - `models/cpu_layers_int4_38_41` (`layer_38..41` INT4, `657 MiB`) + `models/cpu_layers_int4` (`layer_42..47` INT4, `985 MiB`)
  - `models/cpu_head_int4` (`465 MiB`) + `models/cpu_draft_05b_int4` (`295 MiB`, `0 MiB` CMM, `352 MiB` RSS)
  - Shared embeddings/tokenizer from `models/qwen_coder_14b_s4_ctx1024` and `models/qwen_coder_05b_s4_ctx1024`
- **CMM footprint:** `idle 18 MiB` → `loaded 6,095 MiB` → **`aliased 6,718 MiB / 7,040 MiB`** (`caps=[4095, 0, 512, 2048, 3968]`).
- **Context & throughput:** **`4,095` tokens** across the full 4K window (`m6`, `k=5`); `5.388 tok/s` decode / `5.642 tok/s` prefill on the 5-prompt suite (`362/363` match vs `42+6` ref, `RESET_REPRO=PASS`), `4.739 tok/s` at `512`-tok prompt (`7.413 tok/s` prefill), `4.350 tok/s` at `1,500`-tok prompt (`5.938 tok/s` prefill), `6.343 / 4.505 tok/s` in live 2-turn `get_weather` tool calling. Measured thermals `44–46°C`, zero active throttling.

```bash
cd ~/dev/littlebit.axcl
g++ -O3 -std=c++17 -mcpu=cortex-a76 -fopenmp -I/usr/include/axcl \
  benchmarks/m62/native_14b_m6_4k.cpp -L/usr/lib/axcl -laxcl_rt -o benchmarks/m62/native_14b_m6_4k
./benchmarks/m62/native_14b_m6_4k --self-test-cpu   # 0 MiB CMM validation
./benchmarks/m62/native_14b_m6_4k --benchmark       # full 48-layer 4K suite

# Start OpenAI API with tool calling (optional M62_API_KEY env var):
chmod +x benchmarks/m62/serve_14b_m6_4k.sh
HOST=0.0.0.0 PORT=8080 ./benchmarks/m62/serve_14b_m6_4k.sh

# Clean shutdown back to 18 MiB idle CMM:
curl -s -X POST http://127.0.0.1:8080/shutdown
```

See [benchmarks/m62/README.md](../benchmarks/m62/README.md) for copy-pasteable `curl` chat, streaming, and tool-calling examples.

---

## Deployment C — `Qwen2.5-Coder-7B-Instruct` (`M63`, 8K context, CLI/benchmark)

- **Model directories on Pi:**
  - `models/m63_7b_28l_m6_ctx8192` (`qwen2_p6_l0_together.axmodel` … `l27`, `qwen2_post.axmodel`, `model.embed_tokens.weight.bfloat16.bin`, `tokenizer/`)
  - `models/cpu_draft_05b_int4` (`296 MiB`, `0 MiB` CMM, shared with `M62`) + `models/qwen_coder_05b_s4_ctx1024/model.embed_tokens.weight.bfloat16.bin`
- **CMM footprint:** `idle 18 MiB` → `loaded 4,608 MiB` → **`aliased 5,066 MiB / 7,040 MiB`** (`caps=[8191, 0, 512, 2048, 4096, 8128]`).
- **Context & throughput:** **`8,191` tokens (8K)** (`m6`, `k=5`); **`9.886 tok/s` decode / `18.926 tok/s` prefill** on the 5-prompt `m60b` coding suite (`SPEC_EQ_GREEDY=PASS`, `RESET_REPRO=PASS`, `82.92%` acc), `8.037 tok/s` decode at `512` tok (`22.704 tok/s` prefill), `6.626 tok/s` decode at `2,048` tok (`15.668 tok/s` prefill, `100%` acc), and `NEEDLE_PASS=YES` on a `4,525`-token needle test (`10.390 tok/s` prefill, `4.195 tok/s` decode, `46–52°C`, `throttled=0x0`).

```bash
cd ~/dev/littlebit.axcl
g++ -O3 -std=c++17 -fopenmp -march=armv8.2-a+fp16+dotprod -I/usr/include/axcl \
  benchmarks/m63/native_7b_m6_8k.cpp -L/usr/lib/axcl -laxcl_rt -o benchmarks/m63/native_7b_m6_8k
./benchmarks/m63/native_7b_m6_8k --benchmark
python3 benchmarks/m63/test_8k_needle.py --target-tokens 4500
```

See [benchmarks/m63/README.md](../benchmarks/m63/README.md) and [benchmarks/m63/M63_REPORT.md](../benchmarks/m63/M63_REPORT.md) for full details.

---

## Historical 14B demonstrations (superseded by M62)

- Initial paged runtime (`runtime/qwen14b_paged.py`, 35 resident + 13 paged layers): `0.0310 tok/s`.
- Unbatched 1K Python hybrid (`42` NPU + `6` CPU INT4 tail layers + CPU head, persistent KV): `1.795–1.838 tok/s` (`1.946 tok/s` in C++ M60 `benchmarks/m60/native_14b_hybrid.cpp`). See [RESULTS_HYBRID_CPU_20261201.md](RESULTS_HYBRID_CPU_20261201.md) and [DESIGN.md](DESIGN.md).
