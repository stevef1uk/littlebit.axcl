# Licensing and Third-Party Attribution

## LittleBit.AXCL

This repository contains experimental research into
hardware-aware language model compression and deployment
on the Axera AX8850 accelerator.

Independently authored source code is licensed under Apache 2.0.
Third-party materials remain subject to their respective
licences.

## SamsungLabs LittleBit

Upstream:
https://github.com/SamsungLabs/LittleBit

Research revision:
ef9ec709ad40aa1efb46287a96198519e51bfe06

Licence: Creative Commons Attribution-NonCommercial 4.0
International (CC BY-NC 4.0).

https://creativecommons.org/licenses/by-nc/4.0/

LittleBit is used as an external research dependency for
binary factorization, Joint-ITQ initialization and
quantization-aware training.

Its upstream source tree is not redistributed in this
repository.

Users must comply with applicable upstream terms.
Commercial use of upstream LittleBit material is not
authorized by this project.

## Qwen2.5-Coder

Upstream:
https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct

Licence: Apache License, Version 2.0.

https://www.apache.org/licenses/LICENSE-2.0

The original model is used as a teacher and as the source
for conventional S4 quantization experiments.

Original model weights are not included in this repository.

## AXERA

Pulsar2 4.2, AXCL and AXEngine are external dependencies.

https://github.com/AXERA-TECH

Vendor software, firmware and compiler binaries are not
redistributed here.

Redistribution conditions for compiled AXModel artifacts
remain under review.

## Training data

Experimental coding activations were extracted from Python
standard library sources and system C/C++ headers.

Individual source licences must be reviewed before
redistributing training corpora or activation datasets.

## Model artifacts

The project distinguishes:

1. Conventional Qwen S4 compiled models.
2. Experimental LittleBit binary projection checkpoints.
3. Compensated hybrid MLP model artifacts.

Each artifact requires its own provenance, attribution and
licensing assessment before public redistribution.

## Research status

This project is experimental and has not been peer reviewed.
No affiliation with or endorsement by Samsung, Alibaba,
AXERA or M5Stack is implied.
