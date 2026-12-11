#include "common/quantization/quant_block.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace littlebit::common {

namespace {
inline void check_block_dims(int in_features) {
  if (in_features <= 0 || (in_features % kQuantBlockSize) != 0) {
    throw std::invalid_argument("in_features must be a positive multiple of 32");
  }
}
} // namespace

void quantize_row_int4(const float* input, Block* out, int in_features) {
  check_block_dims(in_features);
  const int blocks = in_features / kQuantBlockSize;

  for (int b = 0; b < blocks; ++b) {
    const float* in_b = input + static_cast<size_t>(b) * kQuantBlockSize;
    float rowmax = in_b[0];
    float rowmin = in_b[0];
    for (int j = 1; j < kQuantBlockSize; ++j) {
      rowmax = std::max(rowmax, in_b[j]);
      rowmin = std::min(rowmin, in_b[j]);
    }

    float scale = std::max(rowmax / 7.0f, -rowmin / 8.0f);
    if (!(scale > 1e-12f)) scale = 1e-12f;

    uint8_t packed[16] = {0, 0, 0, 0, 0, 0, 0, 0,
                          0, 0, 0, 0, 0, 0, 0, 0};
    for (int j = 0; j < kQuantBlockSize; ++j) {
      int q = static_cast<int>(std::nearbyint(in_b[j] / scale));
      q = std::clamp(q, -8, 7);
      const uint8_t u = static_cast<uint8_t>(q + 8);
      if (j < 16) {
        packed[j] = static_cast<uint8_t>(packed[j] & 0xF0u) | u;
      } else {
        packed[j - 16] = static_cast<uint8_t>(packed[j - 16] | (u << 4));
      }
    }

    out[b].scale = scale;
    std::memcpy(out[b].q, packed, 16);
  }
}

void dequantize_row_int4(const Block* weights, float* out, int in_features) {
  check_block_dims(in_features);
  const int blocks = in_features / kQuantBlockSize;

  for (int b = 0; b < blocks; ++b) {
    const Block& blk = weights[b];
    float* out_b = out + static_cast<size_t>(b) * kQuantBlockSize;
    for (int j = 0; j < kQuantBlockSize; ++j) {
      const uint8_t byte = blk.q[j & 15];
      const uint8_t u = (j < 16) ? (byte & 0x0Fu) : (byte >> 4);
      out_b[j] = static_cast<float>(static_cast<int>(u) - 8) * blk.scale;
    }
  }
}

void quantize_row_int8(const float* input, int8_t* q, float* scales,
                       int in_features) {
  check_block_dims(in_features);
  const int blocks = in_features / kQuantBlockSize;

  for (int b = 0; b < blocks; ++b) {
    const float* in_b = input + static_cast<size_t>(b) * kQuantBlockSize;
    float amax = 0.0f;
    for (int j = 0; j < kQuantBlockSize; ++j) {
      amax = std::max(amax, std::abs(in_b[j]));
    }
    float scale = amax / 127.0f;
    if (!(scale > 1e-12f)) scale = 1e-12f;
    scales[b] = scale;

    int8_t* q_b = q + static_cast<size_t>(b) * kQuantBlockSize;
    for (int j = 0; j < kQuantBlockSize; ++j) {
      int v = static_cast<int>(std::nearbyint(in_b[j] / scale));
      q_b[j] = static_cast<int8_t>(std::clamp(v, -127, 127));
    }
  }
}

void MatmulWorkspace::ensure(int batch, int in_features) {
  check_block_dims(in_features);
  const size_t qx_size = static_cast<size_t>(batch) * in_features;
  const size_t sc_size = static_cast<size_t>(batch) * (in_features / kQuantBlockSize);
  if (qx.size() != qx_size) qx.assign(qx_size, 0);
  if (act_scales.size() != sc_size) act_scales.assign(sc_size, 0.0f);
}

} // namespace littlebit::common
