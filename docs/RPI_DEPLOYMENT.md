# Raspberry Pi Deployment

## Validated hardware

- Raspberry Pi 5, 8 GB RAM
- M5Stack LLM-8850AI M.2
- Axera AX8850 (reported as AX650N)
- PCIe Gen2 x1
- Accelerator CMM: 7040 MiB

## Validated software

- Debian 13 ARM64
- Kernel 6.12.47+rpt-rpi-2712
- Python 3.13.5
- AXCL firmware/driver 3.6.4
- axclhost package 3.6.5
- Pulsar2 compiler 4.2

Python dependency versions are recorded in
requirements-rpi.txt.

AXCL drivers and AXEngine must be obtained through
the appropriate vendor distribution.

## Full 14B S4 inference

The runtime expects compiled model artifacts under:

models/qwen_coder_14b_s4_ctx1024/

From the repository root, using the configured
Python environment:

    export PYTHONPATH="$PWD"
    export OPENBLAS_NUM_THREADS=1
    export OMP_NUM_THREADS=1

    python -u runtime/qwen14b_paged.py \
        --resident-layers 35 \
        --max-new-tokens 24 \
        --repeat 1

## Validated performance

- All 48 transformer layers executed.
- 35 layers and the output head resident.
- 13 transformer layers paged.
- Mean decode latency: 32.233 seconds/token.
- Decode throughput: 0.0310 tokens/second.
- Correct Python addition function generated.
- Successful EOS termination.
- Accelerator memory returned to baseline after exit.

## Limitations

The runtime uses private AXEngine interfaces for
resident buffers and explicit model unloading.

Compatibility with other AXEngine versions has not
been established.

The requirements file records tested package versions,
not a complete independently validated installation.

Compiled model artifacts are not yet distributed.

The current paged runtime is a research demonstrator,
not a production interactive coding assistant.
