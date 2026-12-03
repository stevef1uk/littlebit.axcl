# M44C native speculative AX8850 runtime

**Current verified deployment, 3 December 2026.** One Raspberry Pi 5, one AX8850, fully resident Qwen2.5-Coder-7B target (28 NPU layers plus head), resident Qwen2.5-Coder-0.5B draft (24 NPU layers plus head). This folder contains native AXCL inference source, the Python launcher/API, a basic function-calling protocol layer and **177 archived reference output token IDs**.

## Build and models

Compiled AXModels and BF16 embeddings are **not shipped**; this build command compiles **only the native C++ executable**. Use compatible installed AXCL headers/runtime and system Python:

```bash
cd ~/dev/littlebit.axcl
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
scripts/build_runtime.sh
```

Equivalent native compile from `benchmarks/m44c`: `g++ -O3 -std=c++17 -I/usr/include/axcl native.cpp -L/usr/lib/axcl -laxcl_rt -o native`.

Under repository `models/`:

- **Target:** `m31_qwen7b_m4_ctx2048`, 28 `qwen2_p4_l{0..27}_together.axmodel` files, `qwen2_post.axmodel`, `model.embed_tokens.weight.bfloat16.bin` (1,089,994,752 bytes), tokenizer.
- **Original draft:** `qwen_coder_05b_s4_ctx1024`, 24 `qwen2_p128_l{0..23}_together.axmodel` files, `qwen2_post.axmodel`, embedding (272,269,312 bytes), tokenizer.
- **Optional draft:** `m45_qwen05b_s4_ctx1024`, converted RTN-INT4 0.5B compiled with Pulsar2 7.0-patch1. Operator transfer/verification and 177-token validation passed; a significant throughput gain was **not established**. Use `--draft-model m45_qwen05b_s4_ctx1024` to select it; original is the default.

Model symlinks are supported if their targets exist. Verify downloaded checkpoint, compiled output, tokenizer and per-file hashes independently. Do not start multiple AXCL workers concurrently; a loaded model needs explicit cleanup.

## Regression and interactive runner

```bash
cd ~/dev/littlebit.axcl
/usr/bin/python3 benchmarks/m44c/run.py --validate-only
/usr/bin/python3 benchmarks/m44c/run.py --draft-model m45_qwen05b_s4_ctx1024 --validate-only
/usr/bin/python3 benchmarks/m44c/run.py --max-new-tokens 1024
```

The launcher uses `reference.json` to test 3 M31 coding prompt completions (17 + 80 + 80 = 177 token IDs). Historical M44C original-draft aggregate **7.774 decode tokens/s**; 1 interactive 256-token generation **8.024 t/s**. The M45 reference run was **7.752 t/s** across 177 tokens, an unmatched comparison. Exact output agreement is **to the M31 RTN target**, not the original BF16 model.

## Persistent OpenAI-compatible API

```bash
cd ~/dev/littlebit.axcl
umask 077
if [ ! -e ~/.m44c_api.env ]; then
  printf 'export M44C_API_KEY=%q\n' "$(openssl rand -hex 24)" > ~/.m44c_api.env
fi
scripts/start_server.sh --host 0.0.0.0 --port 8000 \
  --draft-model m45_qwen05b_s4_ctx1024
```

The original draft is selected by default if the flag is omitted. For a trusted private network only; **unencrypted HTTP and bearer-key authentication are not a public security boundary**. Client base URL `http://PI_HOST:8000/v1`, model `qwen2.5-coder-7b`. `GET /v1/models`, `GET /health`, and `POST /v1/chat/completions`. Greedy text completions, SSE streaming, usage, and native `timings` including `prefill_seconds`, `prefill_tokens_per_second`, `decode_seconds`, `decode_tokens_per_second`, `accepted`, `proposed`, `acceptance_rate`, and `stop_reason` when supplied by native worker.

From a client **with the same key set privately**, the text-only smoke command is:

```bash
curl -fsS http://PI_HOST:8000/v1/chat/completions \
  -H "Authorization: Bearer $M44C_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen2.5-coder-7b","messages":[{"role":"user","content":"Write a Python binary search function."}],"max_tokens":128,"stream":false}' | jq
```

### Real tool/function calling (M48A–D)

The API supports basic `tools`, `tool_choice` (`auto`, `none`, `required`, or explicit named function), assistant `tool_calls` and client-supplied `role: "tool"` messages with a matching call ID. The server prompts the model to emit one JSON tool request and transforms it into a structured OpenAI-style response with `finish_reason: "tool_calls"` on success. It handles the tool result on a **subsequent** chat request.

```bash
curl -fsS http://PI_HOST:8000/v1/chat/completions \
  -H "Authorization: Bearer $M44C_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen2.5-coder-7b","messages":[{"role":"user","content":"What is the weather in Paris?"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather readings for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"tool_choice":"auto","max_tokens":128,"stream":false}' | jq
```

Expected *shape* (not a guaranteed model decision): `choices[0].message.tool_calls[0].function` with `name: "get_weather"` and JSON-encoded `arguments`, and `finish_reason: "tool_calls"`. The **client** implements `get_weather`, calls its weather provider, then appends the previous assistant message and a `{"role":"tool","tool_call_id":"<call id>","content":"<tool result JSON>"}` message on the next request. M48D demonstrated this successfully with a MacBook Open-Meteo client and grounded final answer.

**Important limitations:** The model may return ordinary text for `auto`, and required/forced tool calls can fail on malformed or incomplete output; only one generated tool call is supported. Input checking is basic, **not full JSON Schema validation**. Tool-enabled streaming waits for generation/parsing before issuing tool-call chunks. Neither the Pi HTTP server nor the AX8850 executes client tools; there is no shell access, browser automation, multimodal handling or universal agent framework support.

## Runtime contract and known performance ceiling

Single resident worker serializes inference requests. Native target context **2,047 prompt+completion tokens**, speculative prefix up to **512 positions**, draft context **1,023**. Beyond the speculation limit target decoding becomes sequential, reducing long-response throughput. One observed M44C session occupied **4,892 MiB of 7,040 MiB** and released CMM back to 18 MiB; this is not a guaranteed maximum. Isolated native M44B draft 30.06 t/s is **not** 7B end-to-end throughput. The same 7B long API example with M45 achieved 6.073 t/s for 1,007 generated tokens, versus 9.525 t/s on a 24-token M48 tool call; those are different workloads.

No sustained 8 t/s at 8K context, broad coding-quality equivalence, clean-machine reproduction, robust concurrent client support, automatic crash recovery or hardened public deployment has been established. Stop the service gracefully and verify no worker remains and device CMM returns to idle before restarting. For model build provenance and historical cautions, see [Reproducibility](../../REPRODUCIBILITY.md) and [DESIGN v0.23](../../docs/DESIGN.md).
