#pragma once

#include "common/quantization/quant_block.h"

namespace littlebit::cpu {

using common::Block;
using common::MatmulWorkspace;

// Reference kernels. All implement the same math so results can be compared.
void int4_matmul_scalar(const Block* weights, const float* inputs, float* outputs,
                        int in_features, int out_features, int batch,
                        MatmulWorkspace& workspace, int threads = 1);

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && \
    !defined(LITTLEBIT_FORCE_SCALAR)
void int4_matmul_neon(const Block* weights, const float* inputs, float* outputs,
                      int in_features, int out_features, int batch,
                      MatmulWorkspace& workspace, int threads = 1);
#endif

#if defined(__AVX2__) && (defined(__x86_64__) || defined(__i386__)) && \
    !defined(LITTLEBIT_FORCE_SCALAR)
void int4_matmul_avx2(const Block* weights, const float* inputs, float* outputs,
                      int in_features, int out_features, int batch,
                      MatmulWorkspace& workspace, int threads = 1);
#endif

// Dispatches to the best kernel available on this build/target.
void int4_matmul_bn(const Block* weights, const float* inputs, float* outputs,
                    int in_features, int out_features, int batch,
                    MatmulWorkspace& workspace, int threads = 1);

} // namespace littlebit::cpu
