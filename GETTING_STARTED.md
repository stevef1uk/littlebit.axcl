# Getting started — deploying 7B 8K (`M63`), 7B 2K (`M44C`), or 14B 4K (`M62`) on Raspberry Pi 5 + AX8850

**Updated 6 December 2026.** This guide covers the three deployable coding LLM configurations on a single Raspberry Pi 5 (8 GB) + M5Stack AX8850 (`7,040 MiB` CMM). It documents tested operator workflows, **not** a clean-machine installer — compiled `.axmodel` weights live separately on Hugging Face (`Seahop/Qwen2.5-Coder-7B-Instruct-AX8850-8K`, `Seahop/Qwen2.5-Coder-7B-Instruct-AX8850`, and `Seahop/Qwen2.5-Coder-14B-Instruct-AX8850-4K`).

See also [DESIGN v0.26](docs/DESIGN.md), [REPRODUCIBILITY.md](REPRODUCIBILITY.md), [M63 7B 8K report](benchmarks/m63/M63_REPORT.md), [7B 8K guide](benchmarks/m63/README.md), [7B 2K guide](benchmarks/m44c/README.md), and [14B 4K guide](benchmarks/m62/README.md).

## Choose your model

| Model | Context | AX8850 CMM | Typical Decode / Prefill | Default Interface | Best For |
|---|---:|---:|---|---|---|
| **Option A (New): `Qwen2.5-Coder-7B-Instruct` (`M63`)** | **`8,191` tok (8K)** | `5,066 MiB` | **`9.89 tok/s`** coding (`8.04` @ 512, `6.63` @ 2K, `4.20` @ 4.5K needle `PASS`) / **`18.93–22.70 tok/s`** prefill | OpenAI HTTP (`:8000`) + CLI | Fastest decode & prefill + 8K context |
| **Option B: `Qwen2.5-Coder-7B-Instruct` (`M44C`)** | `2,047` tok (`~512` fast spec prefix) | `4,892 MiB` | **`8.53 tok/s`** HumanEval-50 (`43/50 = 86.0%`; `7.77–8.02` ref; `6.07` at 1K) / `5.22 tok/s` prefill | OpenAI HTTP (`:8000`) | 7B OpenAI API server + SSE/tools |
| **Option C: `Qwen2.5-Coder-14B-Instruct` (`M62`)** | **`4,095` tok (4K)** | `6,718 MiB` | **`5.39–5.62 tok/s`** (`40/50 = 80.0%` HumanEval-50; `4.74` @ 512, `4.35` @ 1.5K) / **`5.64–7.65 tok/s`** prefill | OpenAI HTTP (`:8080`) | 14B 4K OpenAI API server + SSE/tools |

> **Important:** Run **only one** model at a time on the AX8850. Stop any active worker cleanly and confirm `/usr/bin/axcl/axcl-smi` returns to **`18 MiB / 7,040 MiB`** before starting another model.

---

## 1. Prerequisites and environment

- **Pi target:** Raspberry Pi 5 (8 GB), **one** AX8850 / AX650N, Debian 13 ARM64, vendor AXCL runtime (`3.6.4` firmware/driver, `3.6.5` `axclhost` in tested runs), `g++`, AXCL headers/libs (`/usr/include/axcl`, `/usr/lib/axcl`), `curl`, `openssl`, `jq`.
- **Self-contained C++ deployments (`7B 8K` & `14B 4K`):** Built directly with `g++` inside `benchmarks/m63/` (`7B 8K`) and `benchmarks/m62/` (`14B 4K`); they do **not** use `scripts/build_runtime.sh` or `scripts/benchmark.sh` (which belong only to Option B / `M44C`).
- **Pi Python environment:**
  - The C++ benchmark binaries (`native_7b_m6_8k`, `native_14b_m6_4k`) need **no Python packages**.
  - Both OpenAI HTTP servers (`7B 8K` `M63` and `14B 4K` `M62`) plus `benchmarks/m63/test_8k_needle.py` require **only `tokenizers`**.
  - Option B (`7B 2K` `M44C`) additionally requires `transformers`.
- **OMEN build workstation:** Used only if recompiling checkpoints from scratch (`Pulsar2 4.2` / `Pulsar2 7.0-patch1-lite`). End users should download the pre-built weights from Hugging Face.

### Python virtual environment setup (recommended on Debian 13 / Raspberry Pi)

On Debian 13 (`PEP 668` externally managed system Python) or if `pyenv` shadows `python3`, create a small local `.venv` inside the repo:

```bash
cd ~/dev/littlebit.axcl
/usr/bin/python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip tokenizers
# Optional (only needed for Option B / 7B 2K M44C):
# pip install transformers
```

`serve_7b_m6_8k.sh` and `serve_14b_m6_4k.sh` automatically use `.venv/bin/python` if present (otherwise `/usr/bin/python3`, or override with `PYTHON=/path/to/python`).

Quick Pi accelerator & Python check:

```bash
.venv/bin/python -c 'import tokenizers; print("tokenizers OK:", tokenizers.__version__)'
/usr/bin/axcl/axcl-smi
```

*(Note: AXCL may log a benign permission warning for `/tmp/axcl/axcl_logs.txt` during runs; a failed device open or non-18 MiB leaked CMM is NOT benign.)*

---

## Option A — `Qwen2.5-Coder-7B-Instruct` (`M63`, 8K context, `:8000` OpenAI API)

### A1. Required directories under `models/` on the Pi

From [`Seahop/Qwen2.5-Coder-7B-Instruct-AX8850-8K`](https://huggingface.co/Seahop/Qwen2.5-Coder-7B-Instruct-AX8850-8K):

| Directory | Contents | Approx Size |
|---|---|---:|
| `models/m63_7b_28l_m6_ctx8192` | `qwen2_p6_l0_together.axmodel` … `l27`, `qwen2_post.axmodel`, `model.embed_tokens.weight.bfloat16.bin`, `tokenizer/` | `5.5 GiB` |
| `models/cpu_draft_05b_int4` | Exported 24-layer 0.5B INT4 CPU draft (`0 MiB` CMM, shared with `M62`) | `296 MiB` |
| `models/qwen_coder_05b_s4_ctx1024` | `model.embed_tokens.weight.bfloat16.bin` + `tokenizer/` (shared with `M62`) | `271 MiB` |

### A2. Compile on Pi and run 8K benchmarks & needle test

```bash
cd ~/dev/littlebit.axcl
g++ -O3 -std=c++17 -fopenmp -march=armv8.2-a+fp16+dotprod -I/usr/include/axcl \
  benchmarks/m63/native_7b_m6_8k.cpp -L/usr/lib/axcl -laxcl_rt -o benchmarks/m63/native_7b_m6_8k

# 5-prompt coding suite + greedy equivalence + reset reproducibility + 512/2048 scaling:
./benchmarks/m63/native_7b_m6_8k --benchmark

# 4,525-token 8K needle-in-a-haystack verification (exercises group=5, cap=8128):
# Requires `tokenizers` in .venv (or /usr/bin/python3):
.venv/bin/python benchmarks/m63/test_8k_needle.py --target-tokens 4500

/usr/bin/axcl/axcl-smi   # verify returns to 18 MiB / 7040 MiB
```

See [benchmarks/m63/README.md](benchmarks/m63/README.md) and [benchmarks/m63/M63_REPORT.md](benchmarks/m63/M63_REPORT.md) for measured results (`9.886 tok/s` decode, `18.926–22.704 tok/s` prefill, `NEEDLE_PASS=YES`).

### A3. Start 7B 8K OpenAI API server (`http://PI_HOST:8000/v1`)

```bash
cd ~/dev/littlebit.axcl
chmod +x benchmarks/m63/serve_7b_m6_8k.sh
# Optional bearer auth: export M63_API_KEY="$(openssl rand -hex 24)"
HOST=0.0.0.0 PORT=8000 ./benchmarks/m63/serve_7b_m6_8k.sh
```

Wait ~30–40s for initial model load (`curl -sf http://PI_HOST:8000/health` returns `cmm_aliased: 5066`, `max_context: 8191`). Model ID: `qwen2.5-coder-7b-m6-8k`. Supports non-streaming chat, per-cycle SSE streaming, `tools` / `tool_choice` / `role: "tool"`, and clean teardown via `POST /shutdown` (`curl -s -X POST http://127.0.0.1:8000/shutdown`).

---

## Option B — `Qwen2.5-Coder-7B-Instruct` (`M44C`, 2K context, `:8000` OpenAI API)

*(Requires the full repository `scripts/` directory and `M44C` 2K weights from [`Seahop/Qwen2.5-Coder-7B-Instruct-AX8850`](https://huggingface.co/Seahop/Qwen2.5-Coder-7B-Instruct-AX8850).)*

### B1. Required directories under `models/` on the Pi

| Directory | Compiled AXModels | Output Head | Embedding (`model.embed_tokens.weight.bfloat16.bin`) |
|---|---|---|---|
| `models/m31_qwen7b_m4_ctx2048` | `qwen2_p4_l0_together.axmodel` … `l27` | `qwen2_post.axmodel` | `1,089,994,752` B |
| `models/qwen_coder_05b_s4_ctx1024` | `qwen2_p128_l0_together.axmodel` … `l23` | `qwen2_post.axmodel` | `272,269,312` B |
| *Optional:* `models/m45_qwen05b_s4_ctx1024` | 24 0.5B S4 layers (Pulsar2 7.0) | `qwen2_post.axmodel` | symlink to original 0.5B embedding |

### B2. Compile native runner and run 177-token exact regression

```bash
cd ~/dev/littlebit.axcl
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
scripts/check_environment.sh pi
scripts/build_runtime.sh
scripts/benchmark.sh
```

Expected result: exact match on `177` reference token IDs (`benchmarks/m44c/reference.json`), `~7.774 tok/s`, loaded CMM `4,892 MiB`, cleanup to `18 MiB`.

### B3. Start 7B 2K OpenAI API server (`http://PI_HOST:8000/v1`)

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

Model ID: `qwen2.5-coder-7b`. Test with `scripts/test_api.sh http://PI_HOST:8000`. See [benchmarks/m44c/README.md](benchmarks/m44c/README.md).

---

## Option C — `Qwen2.5-Coder-14B-Instruct` (`M62`, 4K context, `:8080` OpenAI API)

From [`Seahop/Qwen2.5-Coder-14B-Instruct-AX8850-4K`](https://huggingface.co/Seahop/Qwen2.5-Coder-14B-Instruct-AX8850-4K):

### C1. Required directories under `models/` on the Pi

| Directory | Contents | Approx Size |
|---|---|---:|
| `models/m62_14b_38l_m6_ctx4096` | `qwen2_p6_l0_together.axmodel` … `l37` (`4K m6`, Pulsar2 7.0 `--parallel 2`) | `5.88 GiB` |
| `models/cpu_layers_int4_38_41` | `layer_38` … `layer_41` INT4 weights (`benchmarks/m62/export_tail_layers.cpp`) | `657 MiB` |
| `models/cpu_layers_int4` | `layer_42` … `layer_47` INT4 weights | `985 MiB` |
| `models/cpu_head_int4` | Dense INT4 LM head (`5120 → 152064`) + `final_norm` | `465 MiB` |
| `models/cpu_draft_05b_int4` | Exported 24-layer 0.5B INT4 CPU draft (`benchmarks/m60/export_draft_05b_int4.cpp`) | `296 MiB` |
| `models/qwen_coder_14b_s4_ctx1024` | BF16 target embeddings (`model.embed_tokens.weight.bfloat16.bin`) + `tokenizer/` | `1.5 GiB` |
| `models/qwen_coder_05b_s4_ctx1024` | BF16 draft embeddings (`model.embed_tokens.weight.bfloat16.bin`) + `tokenizer/` | `271 MiB` |

### C2. Compile on Pi and validate (`0 MiB` CPU check + full 48-layer benchmark)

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

### C3. Start 14B 4K OpenAI API server (`http://PI_HOST:8080/v1`)

```bash
cd ~/dev/littlebit.axcl
chmod +x benchmarks/m62/serve_14b_m6_4k.sh
# Optional bearer auth: export M62_API_KEY="$(openssl rand -hex 24)"
HOST=0.0.0.0 PORT=8080 ./benchmarks/m62/serve_14b_m6_4k.sh
```

Wait ~60–90s for initial model load (`curl -sf http://PI_HOST:8080/health` returns `cmm_aliased: 6718`, `max_context: 4095`). Model ID: `qwen2.5-coder-14b-m6-4k`. Supports non-streaming chat, per-cycle SSE streaming, `tools` / `tool_choice` / `role: "tool"`, and clean teardown via `POST /shutdown` (`curl -s -X POST http://PI_HOST:8080/shutdown`). See [benchmarks/m62/README.md](benchmarks/m62/README.md) for copy-pasteable `curl` examples.

---

## Sample `curl` commands (try the API)

Set the endpoint once (for **Option A / 7B 8K** on `:8000`; for **Option C / 14B 4K**, change `API_URL` to `http://127.0.0.1:8080` and `MODEL` to `qwen2.5-coder-14b-m6-4k`). If you set a bearer key (`M63_API_KEY` or `M62_API_KEY`), add `-H "Authorization: Bearer $M63_API_KEY"` to each `curl`.

```bash
API_URL="http://127.0.0.1:8000"
MODEL="qwen2.5-coder-7b-m6-8k"
```

### 1. Health & NPU memory check
```bash
curl -sf "$API_URL/health" | jq .
```

### 2. Coding completion (with tokens/sec telemetry)
```bash
curl -sf "$API_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"$MODEL\",
    \"messages\": [
      {\"role\": \"user\", \"content\": \"Write a Python LRU cache class using OrderedDict.\"}
    ],
    \"max_tokens\": 256,
    \"stream\": false
  }" | jq '{reply: .choices[0].message.content, performance}'
```

### 3. Streaming SSE
```bash
curl -N "$API_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"$MODEL\",
    \"messages\": [
      {\"role\": \"user\", \"content\": \"Write a Python function is_palindrome(s).\"}
    ],
    \"max_tokens\": 128,
    \"stream\": true
  }"
```

### 4. Tool calling (`tools` / `tool_choice`)
```bash
curl -sf "$API_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"$MODEL\",
    \"messages\": [{\"role\": \"user\", \"content\": \"What is the weather in Paris?\"}],
    \"tools\": [{
      \"type\": \"function\",
      \"function\": {
        \"name\": \"get_weather\",
        \"description\": \"Get current weather for a city\",
        \"parameters\": {
          \"type\": \"object\",
          \"properties\": {\"city\": {\"type\": \"string\"}},
          \"required\": [\"city\"]
        }
      }
    }],
    \"tool_choice\": \"auto\",
    \"max_tokens\": 128,
    \"stream\": false
  }" | jq '{finish_reason: .choices[0].finish_reason, tool_calls: .choices[0].message.tool_calls}'
```

*(Append the returned `tool_calls` message plus `{"role": "tool", "tool_call_id": "...", "content": "..."}` in a follow-up request so the model turns the tool output into a final answer.)*

### 5. Clean shutdown (restores `18 MiB` idle CMM)
```bash
curl -sf -X POST "$API_URL/shutdown"
```

---

## Known limits

- **Context caps:** **`8,191` tokens** on 7B `M63` (`[512, 2048, 4096, 8128]` shape groups), **`4,095` tokens** on 14B `M62` (`[512, 2048, 3968]`), and `2,047` tokens on 7B `M44C` (`~512` speculative prefix).
- **Coding evaluation:** Matched HumanEval-50 (`seed=2029`) measured **`43/50 (86.0%)`** on 7B `M44C` and **`40/50 (80.0%)`** on 14B `M62`; 7B `M63` shares the identical `m31` INT4 weights as `M44C` and passed the `4,525`-token 8K needle test (`NEEDLE_PASS=YES`).
- **Tool calling:** Client-side execution only across all three OpenAI HTTP servers (`7B 8K`, `7B 2K`, and `14B 4K`), one tool call per assistant reply, basic `required`/`additionalProperties` argument validation (not full JSON Schema), buffered output when streaming with active tools.
- **Serving scope:** Single serialized resident worker (`n=1`, greedy), no TLS built in (expose only on a trusted LAN or behind a reverse proxy).
