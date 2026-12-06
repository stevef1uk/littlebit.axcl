# M62 — 48-Layer `Qwen2.5-Coder-14B-Instruct` (`4K m6` Speculative + KV-Aliased Server)

Standalone Raspberry Pi 5 + AX8850 HTTP server and benchmark artifacts for the full 48-layer `Qwen2.5-Coder-14B-Instruct` model (`4,095`-token context, `m6` speculative verification with `k=5`, native C++ KV prefix-aliasing).

- **Architecture:** `38` resident NPU layers (`0..37`, `6,718 MiB / 7,040 MiB` aliased CMM) + `10` NEON CPU INT4 layers (`38..47`) + early-stopping `b4+b2` CPU INT4 LM head + 4K CPU 0.5B INT4 draft.
- **Measured 5-prompt coding benchmark ([M62_REPORT.md](M62_REPORT.md)):** `5.388 tok/s` generation (`86.7%` draft acceptance, `5.261` tok/cyc), `5.642 tok/s` prefill (`7.413 tok/s` at 512 tokens, `4.739 tok/s` decode; `4.350 tok/s` decode at `1,500` tokens).
- **Measured live 2-turn tool round trip (`get_weather("Paris")`):** Turn 1 emitted structured `tool_calls` at `6.343 tok/s` decode (`100%` accept, `5.388 tok/s` prefill); Turn 2 produced a grounded answer at `7.661 tok/s` prefill / `4.505 tok/s` decode.
- **Alternative deployment:** Looking for faster small-context decoding instead of 14B 4K? See the [7B M44C guide](../m44c/README.md) and [Getting started](../../GETTING_STARTED.md) (stop one worker cleanly back to `18 MiB` CMM before starting the other).

## Files

- `m62_worker.cpp` — Persistent C++ AXCL/CPU inference worker (`READY`, `GEN`, `CHUNK`, `DONE`, `QUIT`, `BYE`).
- `m62_server.py` — OpenAI-compatible HTTP server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /shutdown`) using `/usr/bin/python3` + `tokenizers`.
- `tool_protocol.py` — OpenAI-subset tool-calling adapter (`tools`, `tool_choice`, `tool_calls`, `role: "tool"`, single tool call per response, basic argument checks).
- `serve_14b_m6_4k.sh` — On-Pi launcher (verifies model paths, builds `m62_worker` if needed, starts server).
- `native_14b_m6_4k.cpp` — Standalone M62 self-test & 5-prompt / long-context benchmark harness.

## Starting the Server on the Pi

```bash
cd ~/dev/littlebit.axcl
chmod +x benchmarks/m62/serve_14b_m6_4k.sh
HOST=0.0.0.0 PORT=8080 ./benchmarks/m62/serve_14b_m6_4k.sh
```

Model loading takes ~60–90 seconds (`caps=[4095, 0, 512, 2048, 3968]`). Optional bearer authentication can be enabled by exporting `M62_API_KEY`.

## Usage Examples (`curl`)

### Health & Loaded CMM
```bash
curl -s http://192.168.1.60:8080/health | python3 -m json.tool
```

### Non-Streaming Chat + Performance Stats
```bash
curl -s http://192.168.1.60:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5-coder-14b-m6-4k",
    "messages": [{"role": "user", "content": "Write a Python binary search function with type hints."}],
    "max_tokens": 200,
    "stream": false
  }' | python3 -m json.tool
```

### Streaming SSE
```bash
curl -N http://192.168.1.60:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5-coder-14b-m6-4k",
    "messages": [{"role": "user", "content": "Write a Python function is_palindrome(s)."}],
    "max_tokens": 128,
    "stream": true
  }'
```

### Tool Calling (`tools` / `tool_choice`)
```bash
curl -s http://192.168.1.60:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5-coder-14b-m6-4k",
    "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get weather readings for a city",
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"]
        }
      }
    }],
    "tool_choice": "auto",
    "max_tokens": 128,
    "stream": false
  }' | python3 -m json.tool
```

Follow up by appending the assistant `tool_calls` message and `{"role": "tool", "tool_call_id": "<id>", "content": "<JSON result string>"}`.

### Clean Shutdown (Restores `18 MiB` Idle CMM)
```bash
curl -s -X POST http://192.168.1.60:8080/shutdown
```

## Limitations
- Single-request serialized worker (`threading.Lock`); concurrent requests queue cleanly behind active inference.
- Tool calling supports one tool call per assistant turn, basic `required`/`additionalProperties` checks (not full JSON Schema validation), and buffers streamed tool responses until parsing finishes. No server-side code execution.
- Greedy decoding (`temperature=0` equivalent; `n=1`); no speculative sampling beyond greedy exact verification.
