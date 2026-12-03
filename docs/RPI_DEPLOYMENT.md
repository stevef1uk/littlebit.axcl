# Raspberry Pi deployment — current 7B M44C service

**Updated 3 December 2026.** The old paged 14B deployment is a **historical research benchmark**, not the recommended way to start LittleBit today. See [Getting started](../GETTING_STARTED.md) and the [M44C native guide](../benchmarks/m44c/README.md) for fuller model prerequisites.

## Verified test environment

- Raspberry Pi 5, 8 GB RAM; one M5Stack LLM-8850AI / AX8850 (AXCL presents AX650N).
- Debian 13 ARM64, AXCL firmware/driver 3.6.4 and axclhost 3.6.5 in the reported tests.
- 7,040 MiB accelerator CMM; native 7B target + 0.5B draft previously loaded at 4,892 MiB, returning to 18 MiB after cleanup.
- Native C++ runtime linked to installed AXCL headers and `/usr/lib/axcl/libaxcl_rt.so`, and Python 3/Transformers for API/tokenization.

The actual model binaries are *not* in Git. Required model directories are `models/m31_qwen7b_m4_ctx2048` (28 p4 AXModels, target head, BF16 embeddings, tokenizer) and `models/qwen_coder_05b_s4_ctx1024` (24 p128 AXModels, head, embedding, tokenizer). The independently verified `models/m45_qwen05b_s4_ctx1024` is an optional 0.5B draft substitute, not an automatic speed improvement. Consult the corresponding compile provenance rather than guessing filenames or settings.

## Build and validate on the Pi

```bash
cd ~/dev/littlebit.axcl
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
/usr/bin/python3 -c 'import transformers; print(transformers.__version__)'
scripts/check_environment.sh pi
scripts/build_runtime.sh
scripts/benchmark.sh
```

Run only after the required model artifacts are installed and no other AX8850 worker is active. The native build compiles `benchmarks/m44c/native.cpp`, **not** the model AXModels. `scripts/benchmark.sh` loads the models and compares 177 generated token IDs over three prompts to the archived M31 reference. Historical aggregate was 7.774 decode t/s with the original draft; a local result can differ with hardware conditions. Verify native worker shutdown and idle CMM before restarting.

## Start the OpenAI-compatible API

```bash
cd ~/dev/littlebit.axcl
umask 077
if [ ! -e ~/.m44c_api.env ]; then
  printf 'export M44C_API_KEY=%q\n' "$(openssl rand -hex 24)" > ~/.m44c_api.env
fi
scripts/start_server.sh --host 0.0.0.0 --port 8000 \
  --draft-model m45_qwen05b_s4_ctx1024
```

Use `--draft-model qwen_coder_05b_s4_ctx1024` for the original draft. If M45 has not been installed, omit the flag (the original is the default). The API URL is `http://PI_HOST:8000/v1`, model name `qwen2.5-coder-7b`. The source script reads the private key file. Clients must supply a matching bearer token; **do not paste API keys into logs, GitHub or public messages**. Only use this unencrypted HTTP service on a trusted LAN or behind a secured gateway; don't expose to the internet.

Supported: text chat completions, SSE streaming, basic OpenAI-style `tools`/`tool_choice`/`tool_calls` and `tool` results, native prompt/decode timing and acceptance counts. Tools execute on the **client**, never automatically on the Pi. Limits: one generated tool call per reply, simple schema checks, greedy sampling, one resident worker, total target prompt+new tokens at most 2,047; speculative acceleration only inside first ~512 prefix positions. Broad model quality, long-context correctness, service recovery and full agent-framework compatibility are not proven.

## Historical 14B demonstration (not current)

Older `runtime/qwen14b_paged.py` used 35 resident and 13 paged 14B layers and achieved **0.0310 decode tokens/s** on a test. Later 42 NPU + 6 CPU INT4 layers with persistent KV achieved around **1.795 t/s** in a sustained experiment. Both were important research steps; neither is today's 7B native service. See [dated evidence](RESULTS_HYBRID_CPU_20261201.md) and [DESIGN](DESIGN.md).

Vendor firmware/drivers are external; do not install or flash them based on this document. Compiled AXModels and model weights are not redistributed. The complete setup has not been independently repeated on a clean Pi.
