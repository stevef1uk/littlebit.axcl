#include "matmul.h"

namespace littlebit::cpu {

void int4_matmul_bn(const Block* weights, const float* inputs, float* outputs,
                    int in_features, int out_features, int batch,
                    MatmulWorkspace& workspace, int threads) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && \
    !defined(LITTLEBIT_FORCE_SCALAR)
  int4_matmul_neon(weights, inputs, outputs, in_features, out_features, batch,
                   workspace, threads);
#elif defined(__AVX2__) && (defined(__x86_64__) || defined(__i386__)) && \
    !defined(LITTLEBIT_FORCE_SCALAR)
  int4_matmul_avx2(weights, inputs, outputs, in_features, out_features, batch,
                   workspace, threads);
#else
  int4_matmul_scalar(weights, inputs, outputs, in_features, out_features, batch,
                     workspace, threads);
#endif
}

} // namespace littlebit::cpu
