# Getting started: Raspberry Pi + AX8850 coding assistant

Experimental M44C deployment, one accelerator. Start with the validated 7B target and original 0.5B draft. M45 is not yet a supported replacement. See docs/DESIGN.md v0.22 for research history and benchmarks/m44c/README.md for the runtime contract.

## 1. Prerequisites

Clone https://github.com/stevef1uk/littlebit.axcl.git on the build workstation and Pi. Run commands from the repository root. Tested Pi: Pi 5 8 GB, Debian 13 ARM64, M5Stack AX8850, AXCL driver/firmware 3.6.4 and axclhost 3.6.5. Install the matching vendor SDK using its official instructions; this project does not install or flash drivers. System Python must import Transformers. Install g++, curl, jq, rsync and OpenSSH using your distribution's normal package management. On the workstation use Docker and the official Pulsar2 images 4.2 and 7.0-patch1-lite (see https://huggingface.co/AXERA-TECH/Pulsar2). Obtain the images under their applicable terms. Do not mix firmware stacks.

Run `scripts/check_environment.sh pi` on the Pi and `scripts/check_environment.sh omen` on the workstation. Inspect CMM and running processes; stop other accelerator workloads gracefully before inference. Historical idle CMM 18 MiB, total 7040 MiB, M44C loaded 4892 MiB. These are sampled measurements, not guaranteed peaks.

## 2. Obtain models

No compiled models are distributed in this package. If you have trusted copies of the exact deployed models, use them and their original checksums; otherwise follow REPRODUCIBILITY.md to build them. Required directories on the Pi:

| Directory under models/ | Layer files | Head | Embedding bytes |
|---|---|---|---:|
| m31_qwen7b_m4_ctx2048 | qwen2_p4_l0_together.axmodel through l27 | qwen2_post.axmodel | 1089994752 |
| qwen_coder_05b_s4_ctx1024 | qwen2_p128_l0_together.axmodel through l23 | qwen2_post.axmodel | 272269312 |

Each needs `model.embed_tokens.weight.bfloat16.bin` and tokenizer files at its root or tokenizer/ subdirectory. Verify actual files and manifests before starting. On the workstation, `scripts/deploy_rpi.sh user@host /absolute/path/to/repo` transfers prepared models/ directories, dereferences symlinks and verifies SHA256. It refuses existing destination model directories; a failed transfer needs manual inspection before retry. It does not transfer source code: clone/pull the repository separately on the Pi.

## 3. Build and validate (Pi)

```bash
scripts/build_runtime.sh
scripts/benchmark.sh
```

Expect three reference prompts to pass exact token-ID comparison (177 generated tokens total). Historical aggregate decode 7.774 tokens/s, individual 7.442–8.344. Check `axcl-smi` after exit; CMM should return to idle. Do not run benchmark and API concurrently. A mismatch is a failed regression, not a reason to overwrite reference tokens.

Interactive: `/usr/bin/python3 benchmarks/m44c/run.py --max-new-tokens 1024`. This launcher runs regression prompts at startup. Empty prompt exits.

## 4. API (Pi)

For local-only use: `scripts/start_server.sh`. For trusted LAN access, create a secret once (do not overwrite an existing key):

```bash
umask 077
if [ ! -e ~/.m44c_api.env ]; then
  printf 'export M44C_API_KEY=%q\n' "$(openssl rand -hex 24)" > ~/.m44c_api.env
fi
scripts/start_server.sh --host 0.0.0.0 --port 8000
```

Client base URL `http://PI_HOST:8000/v1`, model `qwen2.5-coder-7b`, bearer key from the private configuration. On the client set M44C_API_KEY privately and run `scripts/test_api.sh http://PI_HOST:8000`. Never commit the secret. HTTP is not encrypted; do not expose to the internet. Ctrl+C and inspect worker exit before restarting.

Greedy text-only API; no tools, sampling or multimodal support. Prompt plus completion limited to 2047 tokens, speculative prefix capacity 512, draft context 1024. Longer requests can fall back to slower sequential execution. Prefill timing is estimated in the deployed protocol. Broad coding quality, 8K context, sustained 8 t/s and clean-machine installation are not established.
