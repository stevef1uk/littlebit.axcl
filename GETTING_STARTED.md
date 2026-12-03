# Getting started — native 7B inference on Raspberry Pi + AX8850

**Updated 3 December 2026.** This guide describes the validated M44C architecture and optional M45 draft. It is a reconstruction of operator tests, **not an independently proven clean-machine installation**. No compiled models, weights or vendor binaries are distributed. See [DESIGN v0.23](docs/DESIGN.md), [native runtime details](benchmarks/m44c/README.md) and [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## 1. Prerequisites and environment

- Raspberry Pi 5 (8 GB), **one** AX8850, Debian 13 ARM64, vendor AXCL/AXEngine installation compatible with tested driver/firmware 3.6.4 and axclhost 3.6.5.
- `/usr/bin/python3` on the Pi with `transformers` available; `g++`, vendor AXCL headers and library; `openssl`, `curl` and `jq` if using the example scripts.
- An OMEN/build workstation for **model preparation and AXModel compilation**. The previously used Pulsar2 containers are 4.2 (original draft and checkpoint prep) and 7.0-patch1-lite (M31 target, M45 optional draft). Preserve those version-specific builds; don't assume cross-compiler compatibility.
- Sufficient model and disk storage. Verify source model hashes and the compiled artifact transfer; checkpoint provenance and limitations are in REPRODUCIBILITY.md.

From the cloned repository root on the Pi:

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
scripts/check_environment.sh pi
/usr/bin/python3 -c 'import transformers; print(transformers.__version__)'
```

AXCL warns about `/tmp/axcl/axcl_logs.txt` permissions in some runs without affecting inference. A failed initialization, unknown device or changed firmware/driver is **not** a benign warning. Stop any previous AXCL worker cleanly; do not kill a model while it is loading or flash firmware as a routine repair.

## 2. Install exact local model artifacts

Required directories **under `models/` on the Pi**:

| Directory | Compiled layers | Output head | Embedding file bytes |
|---|---|---|---:|
| `m31_qwen7b_m4_ctx2048` | `qwen2_p4_l0_together.axmodel` … `l27` | `qwen2_post.axmodel` | 1,089,994,752 |
| `qwen_coder_05b_s4_ctx1024` | `qwen2_p128_l0_together.axmodel` … `l23` | `qwen2_post.axmodel` | 272,269,312 |
| **Optional** `m45_qwen05b_s4_ctx1024` | 24 0.5B S4 AXModels compiled with Pulsar2 7.0 | `qwen2_post.axmodel` | same draft embedding symlink is valid |

Each needs `model.embed_tokens.weight.bfloat16.bin` and tokenizer files at model root or `tokenizer/`. The optional M45 artifact was independently transferred and SHA256-checked by the operator and passed exact reference token-ID validation, but did not show a clearly meaningful matched end-to-end speed improvement. Do not mix draft artifacts or silently change defaults. No model files are in the Git repository.

The repository's `scripts/deploy_rpi.sh` transfers prepared model directories and verifies checksums, but it does not install drivers or source code. Review its destination/overwrite restrictions first. Preserving compiled models is more important than rebuilding them without a specific reason.

## 3. Build the **native runner only** and validate on Pi

```bash
cd ~/dev/littlebit.axcl
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
scripts/build_runtime.sh
scripts/benchmark.sh
```

This invokes **g++**, not Pulsar2. The benchmark loads the 7B target and original 0.5B draft, validates three archived M31 prompt/output token sequences (**177 tokens total**) and reports decode throughput. Historical aggregate was **7.774 decode tokens/s**, with individual cases **7.442–8.344**, compared with an earlier **3.728 t/s conventional 7B** run using different compiled weights and workload. If token IDs differ, investigate; don't edit `reference.json` to make the test pass. Check idle CMM when finished (historical loaded 4,892 MiB/7,040 MiB, cleanup 18 MiB).

To validate the optional M45 draft without recompiling the models:

```bash
/usr/bin/python3 benchmarks/m44c/run.py \
  --draft-model m45_qwen05b_s4_ctx1024 --validate-only
```

Interactive testing (re-runs reference prompts before user input):

```bash
/usr/bin/python3 benchmarks/m44c/run.py --max-new-tokens 1024
```

## 4. Start the API server on Pi

Loopback by default:

```bash
scripts/start_server.sh
```

For **trusted LAN** access create a persistent key only once (do not print it):

```bash
umask 077
if [ ! -e ~/.m44c_api.env ]; then
  printf 'export M44C_API_KEY=%q\n' "$(openssl rand -hex 24)" > ~/.m44c_api.env
fi
scripts/start_server.sh --host 0.0.0.0 --port 8000 \
  --draft-model m45_qwen05b_s4_ctx1024
```

Omit `--draft-model` or choose `qwen_coder_05b_s4_ctx1024` to run the original draft. `scripts/start_server.sh` loads the key file; clients must privately set their own `M44C_API_KEY` to the **same** key (for example via a secret manager or local shell configuration). Never publish credentials or expose this unencrypted service directly to the internet. Use `scripts/test_api.sh http://PI_HOST:8000` on a client with `jq` and the bearer key available.

The API base URL is `http://PI_HOST:8000/v1`, model `qwen2.5-coder-7b`. `GET /v1/models`, `GET /health` and `POST /v1/chat/completions` are supported. Nonstreaming responses include native `timings` (separate prompt and decode processing and draft acceptance); SSE streaming is supported.

### Function calling (M48, client-side execution)

The server accepts standard basic OpenAI-style tool definitions and produces structured `tool_calls`. A compatible client must execute the named function itself and send a follow-up `role: "tool"` message with the matching `tool_call_id` and the tool's serialized result. M48D verified a complete loop using a MacBook client, Open-Meteo and a grounded weather response. **The Pi does not execute external tools itself.** See [native runtime guide](benchmarks/m44c/README.md) for a minimal API example. Tool handling supports one generated call per response and basic argument checks, not all JSON Schema features or all agent frameworks.

## 5. Known limits

The target context is **2,047 tokens total (prompt plus new)**. Draft capacity is 1,023 tokens and the fast speculative path is constrained to approximately the first **512 positions**; longer completions fall back to slower sequential decoding. Greedy only, no multimodal inputs, no guaranteed concurrent requests, no full clean-install validation. Short calls can exceed 8 decode t/s; sustained 8 t/s at 8K is **not demonstrated**. The independent, broad coding-quality evaluation remains incomplete. Source and model compatibility should be rechecked after any compiler or runtime change.
