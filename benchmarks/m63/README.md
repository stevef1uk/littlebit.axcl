# M63 — `Qwen2.5-Coder-7B-Instruct` (`8K m6` Speculative + KV-Aliased Native Runtime)

Native C++ AXCL runtime and verification suite for **8K-context (`8,191` tokens)** `Qwen2.5-Coder-7B-Instruct` on Raspberry Pi 5 (8 GB) + a single AX8850 (`7,040 MiB` CMM).

- **Architecture:** All `28` 7B decoder layers + `qwen2_post.axmodel` stay on the AX8850 (`5,066 MiB` CMM via KV prefix-aliasing across buckets `0 / 512 / 2048 / 4096 / 8128`), paired with a `0 MiB`-CMM NEON INT4 `Qwen2.5-Coder-0.5B-Instruct` draft on the Pi 5 CPU (`m6`, `k=5`).
- **Pre-built weights:** [`Seahop/Qwen2.5-Coder-7B-Instruct-AX8850-8K`](https://huggingface.co/Seahop/Qwen2.5-Coder-7B-Instruct-AX8850-8K)
- **Full evidence:** [M63_REPORT.md](M63_REPORT.md)

## Directory layout on Raspberry Pi

Download `m63_7b_28l_m6_ctx8192/`, `cpu_draft_05b_int4/`, and `qwen_coder_05b_s4_ctx1024/` into `~/dev/littlebit.axcl/models/` (if you already downloaded the 14B 4K package, `cpu_draft_05b_int4` and `qwen_coder_05b_s4_ctx1024/model.embed_tokens.weight.bfloat16.bin` are identical and can be shared).

```text
~/dev/littlebit.axcl/models/
├── m63_7b_28l_m6_ctx8192/
│   ├── qwen2_p6_l0_together.axmodel ... qwen2_p6_l27_together.axmodel
│   ├── qwen2_post.axmodel
│   ├── model.embed_tokens.weight.bfloat16.bin
│   └── tokenizer/{tokenizer.json,tokenizer_config.json,vocab.json,merges.txt,config.json,generation_config.json}
├── cpu_draft_05b_int4/
└── qwen_coder_05b_s4_ctx1024/
    └── model.embed_tokens.weight.bfloat16.bin
```

## Build and run on Raspberry Pi

Before running, make sure no other AX8850 server is active (`/usr/bin/axcl/axcl-smi` shows `18 MiB / 7040 MiB`).

```bash
cd ~/dev/littlebit.axcl
g++ -O3 -std=c++17 -fopenmp -march=armv8.2-a+fp16+dotprod -I/usr/include/axcl \
  benchmarks/m63/native_7b_m6_8k.cpp -L/usr/lib/axcl -laxcl_rt -o benchmarks/m63/native_7b_m6_8k

# 5-prompt coding suite + greedy equivalence + reset reproducibility + 512/2048 long-context scaling
./benchmarks/m63/native_7b_m6_8k --benchmark

# 4,525-token 8K needle-in-a-haystack verification (requires `tokenizers`; uses .venv or /usr/bin/python3)
.venv/bin/python benchmarks/m63/test_8k_needle.py --target-tokens 4500 || /usr/bin/python3 benchmarks/m63/test_8k_needle.py --target-tokens 4500

# Verify clean NPU release (18 MiB / 7040 MiB)
/usr/bin/axcl/axcl-smi
```

## OpenAI-compatible HTTP server (`:8000`)

`serve_7b_m6_8k.sh` compiles `m63_worker` if needed and starts `m63_server.py` (supports `/health`, `/v1/models`, `/v1/chat/completions` with SSE streaming & client-side `tools`, and `/shutdown`; optional auth via `M63_API_KEY` or `M44C_API_KEY`).

```bash
cd ~/dev/littlebit.axcl
chmod +x benchmarks/m63/serve_7b_m6_8k.sh
# Optional bearer auth: export M63_API_KEY="$(openssl rand -hex 24)"
HOST=0.0.0.0 PORT=8000 ./benchmarks/m63/serve_7b_m6_8k.sh
```

Quick check & clean shutdown:

```bash
curl -sf http://127.0.0.1:8000/health
curl -sf http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5-coder-7b-m6-8k","messages":[{"role":"user","content":"Write a Python function add(a, b)."}],"max_tokens":64}'
curl -sf -X POST http://127.0.0.1:8000/shutdown
```

## Measured results summary

| Workload | Prefill | Decode | Acceptance | Evidence |
|---|---:|---:|---:|---|
| 5-prompt coding suite (`227` in / `454` out) | **`18.93 tok/s`** | **`9.89 tok/s`** (`2.81×` vs `3.52` greedy) | `82.9%` | [pi_m63_7b_8k_bench.log](pi_m63_7b_8k_bench.log) |
| Long context (`512` tok $\to$ `78` out) | `22.70 tok/s` | `8.04 tok/s` | `85.3%` | [pi_m63_7b_8k_bench.log](pi_m63_7b_8k_bench.log) |
| Long context (`2,048` tok $\to$ `96` out) | `15.67 tok/s` | `6.63 tok/s` | `100.0%` | [pi_m63_7b_8k_bench.log](pi_m63_7b_8k_bench.log) |
| 8K needle-in-a-haystack (`4,525` tok $\to$ `11` out) | `10.39 tok/s` | `4.20 tok/s` | `100.0%` (`NEEDLE_PASS=YES`) | [pi_m63_8k_needle.log](pi_m63_8k_needle.log) |
