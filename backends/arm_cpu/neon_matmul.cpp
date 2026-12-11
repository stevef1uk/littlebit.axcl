#include <cstddef>

#include "matmul.h"

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && \
    !defined(LITTLEBIT_FORCE_SCALAR)
#include <arm_neon.h>
#define LITTLEBIT_HAVE_NEON_KERNEL 1
#endif

#ifdef LITTLEBIT_HAVE_NEON_KERNEL

namespace littlebit::cpu {

void int4_matmul_neon(const Block* weights, const float* inputs, float* outputs,
                      int in_features, int out_features, int batch,
                      MatmulWorkspace& workspace, int threads) {
  const int blocks = in_features / common::kQuantBlockSize;

  for (int t = 0; t < batch; ++t) {
    common::quantize_row_int8(inputs + static_cast<size_t>(t) * in_features,
                              workspace.qx.data() + static_cast<size_t>(t) * in_features,
                              workspace.act_scales.data() + static_cast<size_t>(t) * blocks,
                              in_features);
  }

  const uint8x16_t mask = vdupq_n_u8(0x0F);
  const int8x16_t off = vdupq_n_s8(8);

#pragma omp parallel for schedule(static) if (threads > 1)
  for (int o = 0; o < out_features; ++o) {
    const Block* wrow = weights + static_cast<size_t>(o) * blocks;
    for (int t = 0; t < batch; ++t) {
      const int8_t* xq = workspace.qx.data() + static_cast<size_t>(t) * in_features;
      const float* xscale = workspace.act_scales.data() + static_cast<size_t>(t) * blocks;
      float acc = 0.0f;
      for (int b = 0; b < blocks; ++b) {
        const Block& blk = wrow[b];
        const int8_t* xb = xq + static_cast<size_t>(b) * common::kQuantBlockSize;

        const uint8x16_t packed = vld1q_u8(blk.q);
        const int8x16_t wlo =
            vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), off);
        const int8x16_t whi =
            vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), off);

        const int8x16_t xlo = vld1q_s8(xb);
        const int8x16_t xhi = vld1q_s8(xb + 16);

        int32x4_t d = vdotq_s32(vdupq_n_s32(0), wlo, xlo);
        d = vdotq_s32(d, whi, xhi);
        const int32_t sum = vaddvq_s32(d);

        acc += static_cast<float>(sum) * blk.scale * xscale[b];
      }
      outputs[static_cast<size_t>(t) * out_features + o] = acc;
    }
  }
}

} // namespace littlebit::cpu

#endif
