# LittleBit.AXCL

Hardware-aware extreme LLM compression for
resource-constrained edge AI accelerators.

## Research Preview v0.1

This project investigates LittleBit-2 binary latent
factorization for large coding language models on
the Axera AX8850 accelerator.

## Achievements

- Complete Qwen2.5-Coder-14B S4 model compilation.
- Successful autoregressive generation on Raspberry Pi 5.
- Correct Python code generation and EOS termination.
- Memory-constrained execution of all 48 transformer layers.
- Device-resident packed binary weight inference.
- Real coding-activation quantization-aware training.
- Complete LittleBit hybrid layer-zero MLP.
- Four of five coding responses identical to the BF16
  baseline in the GPU hybrid evaluation.

## Measured results

| Measurement | Result |
|---|---:|
| Physical 14B decode throughput | 0.031 tokens/s |
| Resident transformer layers | 35 of 48 |
| Available accelerator CMM | 7040 MiB |
| Hybrid MLP incremental CMM | 93 MiB |
| Hybrid MLP mean latency | 68.86 ms |
| Hybrid MLP acceptance checks | 7/7 |

## Hardware

- Raspberry Pi 5, 8 GB RAM
- M5Stack LLM-8850AI M.2
- Axera AX8850 / AX650N
- NVIDIA RTX 4070 SUPER development workstation
- Pulsar2 4.2 and AXCL runtime

## Documentation

- [Design Document](docs/DESIGN.md)
- [Physical 14B inference results](results/physical_14b/)

## Next steps

The paging-free hybrid runtime and persistent device-side K/V path have passed
the current validation milestone. No additional runtime optimization, GPU
training, compression experiment, or Pulsar2 compilation is part of this task;
await the next research objective.

## Limitations

The complete working 14B model uses conventional S4
quantization, with S8 output head and BF16 embeddings.

LittleBit compression has been validated for the first
transformer MLP only.

Native binary matrix multiplication has not been
demonstrated on the accelerator.

The project remains experimental and has not been
peer reviewed.

## Acknowledgements

- https://github.com/SamsungLabs/LittleBit
- https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct
- https://github.com/AXERA-TECH

## Licensing

This is an independent research project.
Upstream licensing and attribution requirements apply.
Redistribution rights for model artifacts remain under review.
Independently authored source code is licensed under Apache 2.0.

## Validated paging-free runtime (2026-12-01)

The preferred Pi runtime is `runtime/qwen14b_hybrid_persistent_kv.py`:
42 resident AX8850 NPU S4 layers, six CPU INT4 transformer layers, and a CPU
INT4 output head. It keeps NPU K/V input buffers resident and updates cache
slots with device-to-device copies. The conventional full-cache runtime
`runtime/qwen14b_hybrid_cpu.py` remains the regression reference.

Measured over 30 minutes on the Raspberry Pi 5 / AX8850, persistent-KV
decode averaged **1.795 tokens/s** (P95 latency 0.579 s); end-to-end visible
throughput for repeated short addition requests, including prefill, was
0.936 tokens/s. CMM remained at 6,701 MiB, throttling stayed clear, and all
42 NPU session identities remained unchanged during generation. The five
coding prompts produced identical token IDs and responses in both runtimes.
See [the detailed results](docs/RESULTS_HYBRID_CPU_20261201.md) for the full
correctness matrix, response assessment, telemetry, and limitations.
