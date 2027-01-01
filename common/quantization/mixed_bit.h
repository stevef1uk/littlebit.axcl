#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace littlebit::common {

// Experimental in-memory representation; not a model or GGUF file format.
struct MixedBitRow {
  std::vector<std::uint8_t> bits;
  std::vector<float> scales;
  std::vector<std::uint8_t> data;
};

struct MixedBitStats {
  std::size_t weights;
  std::size_t logical_bytes;
  double rmse;
  double max_abs_error;
};

MixedBitRow quantize_mixed_bit_row(const std::vector<float>& input,
                                   const std::vector<std::uint8_t>& bits);
std::vector<float> dequantize_mixed_bit_row(const MixedBitRow& row);
MixedBitStats measure_mixed_bit_row(const std::vector<float>& input,
                                    const MixedBitRow& row);

} // namespace littlebit::common
