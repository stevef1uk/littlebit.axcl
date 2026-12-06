# Getting started — deploying 7B (`M44C`) or 14B 4K (`M62`) on Raspberry Pi 5 + AX8850

**Updated 6 December 2026.** This guide covers **both deployable coding LLMs** on a single Raspberry Pi 5 (8 GB) + M5Stack AX8850 (`7,040 MiB` CMM). It documents tested operator workflows, **not** a clean-machine installer — no model weights, compiled `.axmodel` files, or vendor binaries are distributed in Git.

See also [DESIGN v0.26](docs/DESIGN.md), [REPRODUCIBILITY.md](REPRODUCIBILITY.md), [7B native guide](benchmarks/m44c/README.md), and [14B 4K guide](benchmarks/m62/README.md).

## Choose your model

| Model | Context | AX8850 CMM | Typical Decode / Prefill | Default Port | Best For |
|---|---:|---:|---|---:|---|
| **Option A: `Qwen2.5-Coder-7B-Instruct` (`M44C`)** | `2,047` tok (`~512` fast spec prefix) | `4,892 MiB` | **`~7.8–8.0 tok/s`** (`6.1 tok/s` long) / `~5 tok/s` prefill | `:8000` | Fastest token rate, smaller CMM footprint |
| **Option B: `Qwen2.5-Coder-14B-Instruct` (`M62`)** | **`4,095` tok (4K)** full window | `6,718 MiB` | **`~5.4 tok/s`** (`4.7` at 512 ctx, `4.4` at 1,500 ctx) / **`5.6–7.7 tok/s`** prefill | `:8080` | Stronger 14B coding accuracy, 4K context, tool calling |

> **Important:** Run **only one** model server at a time on the AX8850. Stop any active worker cleanly and confirm `/usr/bin/axcl/axcl-smi` returns to **`18 MiB / 7,040 MiB`** before starting the other model.

---

## 1. Prerequisites and environment

- **Pi target:** Raspberry Pi 5 (8 GB), **one** AX8850 / AX650N, Debian 13 ARM64, vendor AXCL runtime (`3.6.4` firmware/driver, `3.6.5` `axclhost` in tested runs), `g++`, AXCL headers/libs (`/usr/include/axcl`, `/usr/lib/axcl`), `curl`, `openssl`, `jq`.
- **Pi Python (`/usr/bin/python3`):** `transformers` (for 7B `benchmarks/m44c/server.py`) and `tokenizers` (for 14B `benchmarks/m62/m62_server.py`). Do not modify the existing Python environment unnecessarily.
- **OMEN build workstation:** Used for model conversion and Pulsar2 compilation (`Pulsar2 4.2` and `Pulsar2 7.0-patch1-lite` / `littlebit-pulsar2-v7`). Never rebuild existing verified `.axmodel` artifacts unless needed.

Quick Pi environment check:

```bash
cd ~/dev/littlebit.axcl
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
scripts/check_environment.sh pi
/usr/bin/python3 -c 'import transformers, tokenizers; print(transformers.__version__)'
/usr/bin/axcl/axcl-smi
```

*(Note: AXCL may log a benign permission warning for `/tmp/axcl/axcl_logs.txt` during runs; a failed device open or non-18 MiB leaked CMM is NOT benign.)*

---

## Option A — `Qwen2.5-Coder-7B-Instruct` (`M44C`, 2K context)

### A1. Required directories under `models/` on the Pi

| Directory | Compiled AXModels | Output Head | Embedding (`model.embed_tokens.weight.bfloat16.bin`) |
|---|---|---|---|
| `models/m31_qwen7b_m4_ctx2048` | `qwen2_p4_l0_together.axmodel` … `l27` | `qwen2_post.axmodel` | `1,089,994,752` B |
| `models/qwen_coder_05b_s4_ctx1024` | `qwen2_p128_l0_together.axmodel` … `l23` | `qwen2_post.axmodel` | `272,269,312` B |
| *Optional:* `models/m45_qwen05b_s4_ctx1024` | 24 0.5B S4 layers (Pulsar2 7.0) | `qwen2_post.axmodel` | symlink to original 0.5B embedding |

### A2. Compile native runner (`g++`) and run 177-token exact regression

```bash
cd ~/dev/littlebit.axcl
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
scripts/build_runtime.sh
scripts/benchmark.sh
```

Expected historical result: exact match on `177` reference token IDs (`benchmarks/m44c/reference.json`), `~7.774 tok/s`, loaded CMM `4,892 MiB`, cleanup to `18 MiB`. Optional M45 check: `/usr/bin/python3 benchmarks/m44c/run.py --draft-model m45_qwen05b_s4_ctx1024 --validate-only`.

### A3. Start 7B OpenAI API server (`http://PI_HOST:8000/v1`)

```bash
# Loopback only:
scripts/start_server.sh

# Trusted LAN (protected by bearer key):
umask 077
if [ ! -e ~/.m44c_api.env ]; then
  printf 'export M44C_API_KEY=%q\n' "$(openssl rand -hex 24)" > ~/.m44c_api.env
fi
scripts/start_server.sh --host 0.0.0.0 --port 8000
```

Model ID: `qwen2.5-coder-7b`. Test with `scripts/test_api.sh http://PI_HOST:8000`.

---

## Option B — `Qwen2.5-Coder-14B-Instruct` (`M62`, 4K context)

### B1. Required directories under `models/` on the Pi

| Directory | Contents | Approx Size |
|---|---|---:|
| `models/m62_14b_38l_m6_ctx4096` | `qwen2_p6_l0_together.axmodel` … `l37` (`4K m6`, Pulsar2 7.0 `--parallel 2`) | `5.88 GiB` |
| `models/cpu_layers_int4_38_41` | `layer_38` … `layer_41` INT4 weights (`benchmarks/m62/export_tail_layers.cpp`) | `657 MiB` |
| `models/cpu_layers_int4` | `layer_42` … `layer_47` INT4 weights | `985 MiB` |
| `models/cpu_head_int4` | Dense INT4 LM head (`5120 → 152064`) + `final_norm` | `465 MiB` |
| `models/cpu_draft_05b_int4` | Exported 24-layer 0.5B INT4 draft (`benchmarks/m60/export_draft_05b_int4.cpp`) | `295 MiB` |
| `models/qwen_coder_14b_s4_ctx1024` | BF16 target embeddings (`model.embed_tokens.weight.bfloat16.bin`) + `tokenizer/` | shared |
| `models/qwen_coder_05b_s4_ctx1024` | BF16 draft embeddings (`model.embed_tokens.weight.bfloat16.bin`) | shared |

### B2. Compile on Pi and validate (`0 MiB` CPU check + full 48-layer benchmark)

```bash
cd ~/dev/littlebit.axcl
g++ -O3 -std=c++17 -mcpu=cortex-a76 -fopenmp -I/usr/include/axcl \
  benchmarks/m62/native_14b_m6_4k.cpp -L/usr/lib/axcl -laxcl_rt -o benchmarks/m62/native_14b_m6_4k

# CPU tail + early-stop head + 4K 0.5B draft check (0 MiB CMM):
./benchmarks/m62/native_14b_m6_4k --self-test-cpu

# Full 48-layer 4K m6 suite (requires 18 MiB idle CMM; ~9-10 min):
./benchmarks/m62/native_14b_m6_4k --benchmark
/usr/bin/axcl/axcl-smi   # verify returns to 18 MiB / 7040 MiB
```

### B3. Start 14B 4K OpenAI API server (`http://PI_HOST:8080/v1`)

```bash
cd ~/dev/littlebit.axcl
chmod +x benchmarks/m62/serve_14b_m6_4k.sh
# Optional bearer auth: export M62_API_KEY="$(openssl rand -hex 24)"
HOST=0.0.0.0 PORT=8080 ./benchmarks/m62/serve_14b_m6_4k.sh
```

Wait ~60–90s for initial model load (`curl -sf http://PI_HOST:8080/health` returns `cmm_aliased: 6718`, `max_context: 4095`). Model ID: `qwen2.5-coder-14b-m6-4k`. Supports non-streaming chat, per-cycle SSE streaming, `tools` / `tool_choice` / `role: "tool"`, and clean teardown via `POST /shutdown` (`curl -s -X POST http://PI_HOST:8080/shutdown`). See [benchmarks/m62/README.md](benchmarks/m62/README.md) for copy-pasteable `curl` examples.

---

## Known limits (both deployments)

- **Context caps:** `2,047` tokens total on 7B (`~512` speculative prefix); **`4,095` tokens** total on 14B M62 (`[512, 2048, 3968]` shape groups). Neither currently provides 8K context.
- **Tool calling:** Client-side execution only, one tool call per assistant reply, basic `required`/`additionalProperties` argument validation (not full JSON Schema), buffered output when streaming with active tools.
- **Serving scope:** Single serialized resident worker (`n=1`, greedy), no TLS built in (expose only on a trusted LAN or behind a reverse proxy). Broad coding benchmarks against unquantized BF16 remain pending.
