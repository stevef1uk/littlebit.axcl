# M44C native Raspberry Pi inference runtime

Experimental, single AX8850, greedy Qwen2.5-Coder-7B with a 0.5B speculative draft. This directory preserves the operator-supplied deployed source, not a new inference implementation.

## Prerequisites and build

Use the existing Pi AXCL SDK/driver installation (tested driver/firmware 3.6.4, axclhost 3.6.5), g++, system Python 3 and Transformers. From repository root:

```sh
cd benchmarks/m44c
g++ -O3 -std=c++17 -I/usr/include/axcl native.cpp -L/usr/lib/axcl -laxcl_rt -o native
cd ../..
```

Required local model directories (not included):

- `models/m31_qwen7b_m4_ctx2048`: 28 `qwen2_p4_l{0..27}_together.axmodel` files, `qwen2_post.axmodel`, BF16 embedding file and tokenizer.
- `models/qwen_coder_05b_s4_ctx1024`: 24 `qwen2_p128_l{0..23}_together.axmodel` files, `qwen2_post.axmodel`, BF16 embedding file and tokenizer.

Both embedding files must be named `model.embed_tokens.weight.bfloat16.bin`. Tokenizer files can reside in the model directory or its `tokenizer` subdirectory. Existing verified symlinks are supported. See DESIGN.md for compiler settings and provenance. Do not run two workers on the same accelerator concurrently.

## Interactive and validation

From repository root:

```sh
/usr/bin/python3 benchmarks/m44c/run.py --validate-only
/usr/bin/python3 benchmarks/m44c/run.py --max-new-tokens 1024
```

The interactive launcher always runs the three saved regression prompts first; its default output limit is 256. Empty prompt exits. The API has a separate default of 1024.

## API service

Stop any existing worker before startup. Create a persistent secret once, without committing it:

```sh
umask 077
printf 'export M44C_API_KEY=%q\n' "$(openssl rand -hex 24)" > ~/.m44c_api.env
```

For subsequent starts, from repository root:

```sh
source ~/.m44c_api.env
/usr/bin/python3 benchmarks/m44c/server.py --host 0.0.0.0 --port 8000
```

Use a trusted LAN only; HTTP is unencrypted. LAN binding requires a key. Client base URL `http://rpi8c:8000/v1`, model `qwen2.5-coder-7b`. Set the client bearer token to the saved key. Loopback is the default binding.

```sh
curl -s http://rpi8c:8000/v1/chat/completions \
  -H "Authorization: Bearer $M44C_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen2.5-coder-7b","messages":[{"role":"user","content":"Write a Python binary search function."}],"max_tokens":512,"stream":false}' | jq
```

Run the client on a machine with the key set locally. Supports GET /v1/models, GET /health and POST /v1/chat/completions, text messages, SSE streaming and serialized requests. Non-streaming responses include usage and timings; streaming optionally includes usage. The server logs prefill and decode rates separately. Current native DONE protocol contains only token count and decode seconds, so prefill is estimated including host overhead, and acceptance is not reported. Stop reason is inferred, not authoritative. Sampling controls are not implemented; greedy only. No tools or multimodal support. Context is capped at 2047 prompt plus completion tokens; speculative verification stops beyond prefix capacity 512. Long-context boundary correctness, broad coding quality, robust service recovery and sustained energy remain unverified. Do not expose publicly. Ctrl+C stops the server; verify worker exit and CMM before restarting.
