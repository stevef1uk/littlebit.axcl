#pragma once

#include <cstdint>
#include <vector>

namespace littlebit::common {

constexpr int kQuantBlockSize = 32;

// 32 signed int4 values (offset-8, packed) plus one f32 scale.
struct Block {
  float scale;
  uint8_t q[16];
};
static_assert(sizeof(Block) == 20, "Block must be 20 bytes");

// Export-time quantization: per-block scale max(max/7, -min/8), values -8..7
// stored offset by +8, low nibble = elems 0..15, high nibble = elems 16..31.
void quantize_row_int4(const float* input, Block* out, int in_features);

// Reconstruct an int4 row into f32.
void dequantize_row_int4(const Block* weights, float* out, int in_features);

// Runtime activation quantization: symmetric int8 per 32-element block.
void quantize_row_int8(const float* input, int8_t* q, float* scales,
                       int in_features);

// Reusable activation buffers for matmul kernels.
struct MatmulWorkspace {
  std::vector<int8_t> qx;
  std::vector<float> act_scales;

  void ensure(int batch, int in_features);
};

} // namespace littlebit::common
