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

1. Quantize the output head to S4.
2. Eliminate model paging.
3. Extend LittleBit compression across transformer layers.
4. Optimize packed binary execution.
5. Establish independent coding-quality benchmarks.
6. Integrate with the Raspberry Pi chatbot.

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
