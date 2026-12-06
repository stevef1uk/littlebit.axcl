# Using LittleBit.AXCL Beyond Raspberry Pi + AX8850

This project was engineered specifically to fit `Qwen2.5-Coder-7B` and `Qwen2.5-Coder-14B` (4K context) into a single **AX8850 M.2 card (`7,040 MiB` device CMM)** attached to a **Raspberry Pi 5**. It is **not** a drop-in replacement for CUDA inference engines when a model already fits inside GPU VRAM.

However, both parts of the codebase and several of the underlying systems techniques transfer directly to other Linux hosts, tight-VRAM GPUs, and other fixed-shape edge NPUs.

> **Scope note:** Throughput numbers cited below (`976.5 ms/cycle`, `35.154 tok/s`, etc.) are measured on Raspberry Pi 5 + AX8850 ([M62_REPORT.md](../benchmarks/m62/M62_REPORT.md)). Cross-platform speedups on x86-64 hosts, CUDA GPUs, or non-AXERA NPUs are architectural expectations, not measured claims. Conventional INT4/S4 arithmetic is used throughout; no native binary arithmetic or full sub-bit model is claimed.

---

## 1. What runs almost directly on other Linux hosts

### Any Linux PC or SBC with an AX8850 / AX650N card (x86-64 or ARM64)
- The compiled `.axmodel` graphs target the **AX8850/AX650N chip itself**, not the host CPU architecture. Any x86-64 desktop/workstation (such as the OMEN build host), mini-PC, or ARM SBC running AXCL with an M.2/PCIe AX8850 can execute the same NPU graphs via `libaxcl_rt.so`.
- On the Raspberry Pi 5, **62.7% (`612.7 ms` of `976.5 ms/cycle`)** of the 14B 4K speculative cycle is spent on the host CPU rather than the NPU:
  - `10` CPU INT4 tail layers (`38..47`): `346.1 ms/cycle`
  - Early-stopping CPU INT4 LM head: `104.5 ms/cycle`
  - `0.5B` INT4 CPU draft (`k=5` + rollback): `162.1 ms/cycle`
  - NPU (`38` layers) + KV D2D commit combined: `363.7 ms/cycle` (`37.3%`)
- Porting the ARM NEON INT4 dot-product inner loop (`benchmarks/m62/m62_worker.cpp`, `dot_int4_neon`) to **x86 AVX2/AVX-512** (or running the `0.5B` draft and CPU tail on an x86 GPU/CPU with higher memory bandwidth) directly targets that `612.7 ms` host fraction without recompiling the 38 `.axmodel` NPU layers.

### Reusable OpenAI HTTP + tool-calling wrapper
- [`benchmarks/m62/m62_server.py`](../benchmarks/m62/m62_server.py) and [`benchmarks/m62/tool_protocol.py`](../benchmarks/m62/tool_protocol.py) are pure Python stdlib + `tokenizers` (zero AXCL imports). They manage any C++ or Python engine over a line-oriented 5-command `stdin`/`stdout` protocol:
  - Startup: worker prints `READY {"cmm_idle":...,"max_context":4095,...}`
  - Request: server sends `GEN <max_tokens> <tok0> <tok1> ...`
  - Streaming: worker flushes `CHUNK <id0> <id1> ...` per speculative cycle
  - Completion: worker flushes `DONE {prompt_tokens, completion_tokens, prompt_tok_s, decode_tok_s, draft_accepted, draft_proposed, ...}`
  - Shutdown: server sends `QUIT` → worker frees device sessions cleanly and prints `BYE`
- Any other backend (`llama.cpp`, ONNX Runtime, another NPU SDK) implementing that text protocol inherits `/v1/chat/completions`, SSE streaming, per-cycle timing telemetry, and OpenAI-style `tools` / `tool_calls` support.

---

## 2. Architecture patterns that transfer to GPUs and other edge NPUs

Even if you never touch AXCL, four implementation techniques from the 14B 4K runtime apply directly to memory-constrained inference elsewhere:

### A. Speculative batching rescues hybrid CPU-offloaded tail layers
When a model slightly exceeds accelerator memory (e.g., running a **32B or 70B** model partially offloaded onto an **8–12 GB RTX GPU** such as an RTX 4070 SUPER), batch-1 decode stalls on host DDR bandwidth for the CPU-resident layers. Verifying `k=5` draft proposals (`width=6`) turns those CPU tail layers from memory-bound GEMV into cache-friendly **batch-6 GEMM** — delivering a measured `2.7–2.9×` CPU speedup on Pi 5 and letting `10` CPU layers coexist inside a `5.4 tok/s` loop.

### B. Zero-VRAM CPU drafting frees device memory for target layers
Placing the small speculative draft on host CPU instead of device memory frees `~400–512 MiB` of precious accelerator RAM so additional target layers stay resident. On Pi 5 CPU alone, the block-32 INT4 `0.5B` draft runs at **`35.154 tok/s`** using `352 MiB` host RAM and **`0 MiB` device memory**, achieving **`86.7%` acceptance** against the 14B target. On desktop CPUs/unified memory or tight-VRAM GPUs, keeping the draft on host RAM lets you fit 2–4 extra target layers on the GPU.

### C. Zero-copy KV prefix-aliasing across static shape buckets
Fixed-shape NPU compilers (AXERA Pulsar2, Rockchip RKNN, Hailo, Qualcomm QNN, Intel NPU, or static TensorRT / CUDA Graph buckets) typically duplicate input `K_cache` / `V_cache` buffers per shape group (`cap = 512 / 2048 / 3968`). By taking caller ownership of device allocations and aliasing all verification groups (`g >= 2`) onto the primary KV cache buffer (`benchmarks/m61/test_kv_alias.cpp`), we cut 4K memory from `202` to **`176.5 MiB/layer`** (`~969 MiB` saved across 38 layers, `0` bit diffs) and removed prior-KV copy overhead (`10.35 ms/cycle` total commit across 38 layers).

### D. Early-stopping batched LM head verification
In speculative decoding over large vocabularies (`152,064` tokens in Qwen2.5), running the full dense `hidden × vocab` head for all `w=6` candidate rows wastes compute whenever an early draft token mismatches. Splitting into `batch-4` first (`verify_m6_early`), checking mismatches before evaluating rows `5..6`, reduces head cost proportionally whenever acceptance falls below 100%.

---

## 3. When NOT to use this project

- **Models that already fit in desktop/laptop GPU VRAM:** If you want to run Qwen2.5-Coder-7B or 14B INT4/GGUF on an RTX 4070 SUPER (12 GB VRAM) or Apple Silicon GPU, use **`llama.cpp`**, **`vLLM`**, **`ExLlamaV2`**, **`TensorRT-LLM`**, or **`mlx-lm`**. Dedicated GPU kernels run an order of magnitude faster (`40–100+ tok/s`) with native flash attention and full batching.
- **Multi-user / concurrent production serving:** Both Pi servers serialize requests under a single worker lock (`n=1`, greedy).

---

## Related links

- [Project README](../README.md) — overview of both Raspberry Pi + AX8850 deployments
- [Project overview](OVERVIEW.md) — 7B vs 14B 4K architectures and measured comparisons
- [Design v0.26](DESIGN.md) — full engineering log and artifact inventory
- [Licensing](LICENSES.md) — attribution and third-party model/SDK restrictions
