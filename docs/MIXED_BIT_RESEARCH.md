# Mixed-bit quantization research

The experimental `MixedBitRow` API packs independently selected 2-, 4- and
8-bit blocks of 32 values. Four-bit blocks reuse LittleBit's existing
`Block` quantizer and nibble layout; eight-bit blocks reuse its symmetric
INT8 quantizer. Two-bit blocks use an independently implemented offset
encoding and FP32 scale. The caller chooses each block's width explicitly.

The measurement helper reports reconstruction RMSE, maximum absolute
error and logical storage: packed bytes plus one FP32 scale and one width
byte per block. It excludes vector capacity, allocator and file metadata.
This is an in-memory research representation, not a stable file format,
GGUF compatibility, an inference kernel or an automatic bit allocator.

Research references: [llama.cpp tensor encoding schemes](https://github.com/ggml-org/llama.cpp/wiki/Tensor-Encoding-Schemes)
discusses mixed widths and block metadata;
[Marlin](https://github.com/IST-DASLab/marlin) describes weight reuse,
layout and dequantization scheduling for a GPU FP16-by-INT4 kernel. Neither
GPU throughput nor kernel behavior is assumed to transfer to Cortex-A76;
no code was copied from these projects.

Future work needs representative tensors, output-quality checks and approved
Pi measurements comparing memory traffic, metadata overhead, dequantization
and end-to-end inference against the existing INT4 baseline. Synthetic
round-trip tests alone do not establish a performance or quality gain.
