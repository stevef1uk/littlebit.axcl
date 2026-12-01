# LittleBit.AXCL

Experimental research into running Qwen2.5-Coder-14B-Instruct on a Raspberry Pi 5 (8 GB) with an M5Stack LLM-8850AI / Axera AX8850 accelerator.

## Two complementary research streams

```mermaid
flowchart LR
 A[OMEN: learned MLP compression] -.-> C[Future integrated runtime]
 B[Pi: resident S4 and CPU inference] -.-> C
```

The working conventional Pi runtime reaches 1.772–1.774 tokens/s in initial persistent-KV tests. Separately, the layer-one compressed MLP has a calculated 54.936 MiB weight payload, approximately 7.37 times smaller than BF16. Two compressed MLPs have been tested in the full model on OMEN, with a 4/5 coding smoke-test score. These are separate achievements, not a demonstration of a complete LittleBit model on Pi.

## Documentation

- [Visual architecture overview](docs/OVERVIEW.md) — start here.
- [Technical design and research history](docs/DESIGN.md).
- [Results summary](docs/RESULTS_SUMMARY.md).
- [Next engineering tasks](NEXT_TASK.md).

## Environment

OMEN: RTX 4070 SUPER, Pulsar2 4.2 container and PyTorch research environment. Pi: AXCL runtime, resident NPU sessions and ARM CPU INT4 kernels. Consult DESIGN for experiment-specific reproduction instructions; no universal installation command has been validated here.

## Research and licensing

Experimental, not peer reviewed. Upstream LittleBit is CC BY-NC 4.0 at the inspected revision; Qwen2.5-Coder-14B-Instruct is Apache 2.0. Vendor redistribution rights remain unresolved. Do not infer permission to redistribute weights or compiled artifacts from this documentation. See DESIGN for details.
