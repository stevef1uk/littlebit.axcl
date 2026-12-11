#include "matmul.h"

#include <cstddef>
#include <cstdint>

namespace littlebit::cpu {

void int4_matmul_scalar(const Block* weights, const float* inputs,
                        float* outputs, int in_features, int out_features,
                        int batch, MatmulWorkspace& workspace, int threads) {
  const int blocks = in_features / common::kQuantBlockSize;

  for (int t = 0; t < batch; ++t) {
    common::quantize_row_int8(inputs + static_cast<size_t>(t) * in_features,
                              workspace.qx.data() + static_cast<size_t>(t) * in_features,
                              workspace.act_scales.data() + static_cast<size_t>(t) * blocks,
                              in_features);
  }

#pragma omp parallel for schedule(static) if (threads > 1)
  for (int o = 0; o < out_features; ++o) {
    const Block* wrow = weights + static_cast<size_t>(o) * blocks;
    for (int t = 0; t < batch; ++t) {
      const int8_t* xq = workspace.qx.data() + static_cast<size_t>(t) * in_features;
      const float* xscale = workspace.act_scales.data() + static_cast<size_t>(t) * blocks;
      float acc = 0.0f;
      for (int b = 0; b < blocks; ++b) {
        const Block& blk = wrow[b];
        const uint8_t* q = blk.q;
        const int8_t* xb = xq + static_cast<size_t>(b) * common::kQuantBlockSize;

        int32_t sum = 0;
        for (int j = 0; j < 16; ++j) {
          const int lo = static_cast<int>(q[j] & 0x0Fu) - 8;
          const int hi = static_cast<int>(q[j] >> 4) - 8;
          sum += lo * static_cast<int>(xb[j]);
          sum += hi * static_cast<int>(xb[j + 16]);
        }
        acc += static_cast<float>(sum) * blk.scale * xscale[b];
      }
      outputs[static_cast<size_t>(t) * out_features + o] = acc;
    }
  }
}

} // namespace littlebit::cpu
