#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "common/quantization/mixed_bit.h"
#include "common/quantization/quant_block.h"

using namespace littlebit::common;

int main() {
  std::vector<float> input(96);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>(static_cast<int>(i % 19) - 9) / 7.0f;
  }
  const auto row = quantize_mixed_bit_row(input, {2, 4, 8});
  assert(row.data.size() == 8 + 16 + 32);
  const auto decoded = dequantize_mixed_bit_row(row);
  assert(decoded.size() == input.size());
  Block reference{};
  quantize_row_int4(input.data() + 32, &reference, kQuantBlockSize);
  float reference_values[kQuantBlockSize];
  dequantize_row_int4(&reference, reference_values, kQuantBlockSize);
  for (int i = 0; i < kQuantBlockSize; ++i) {
    assert(row.data[8 + static_cast<std::size_t>(i % 16)] ==
           reference.q[i % 16]);
    assert(decoded[32 + static_cast<std::size_t>(i)] == reference_values[i]);
  }
  std::int8_t reference_int8[kQuantBlockSize];
  float reference_scale;
  quantize_row_int8(input.data() + 64, reference_int8, &reference_scale,
                    kQuantBlockSize);
  assert(row.scales[2] == reference_scale);
  for (int i = 0; i < kQuantBlockSize; ++i) {
    assert(decoded[64 + static_cast<std::size_t>(i)] ==
           static_cast<float>(reference_int8[i]) * reference_scale);
  }
  const auto stats = measure_mixed_bit_row(input, row);
  assert(stats.weights == 96 && stats.logical_bytes == 71);
  assert(stats.rmse > 0.0 && stats.max_abs_error >= stats.rmse);

  const auto two = measure_mixed_bit_row(input, quantize_mixed_bit_row(input, {2, 2, 2}));
  const auto eight = measure_mixed_bit_row(input, quantize_mixed_bit_row(input, {8, 8, 8}));
  assert(eight.rmse < two.rmse && eight.logical_bytes > two.logical_bytes);

  const std::vector<float> zeros(32, 0.0f);
  const auto zero_row = quantize_mixed_bit_row(zeros, {2});
  for (float value : dequantize_mixed_bit_row(zero_row)) assert(value == 0.0f);

  bool rejected = false;
  try {
    quantize_mixed_bit_row(input, {2, 3, 8});
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
  rejected = false;
  try {
    auto invalid = row;
    invalid.scales[0] = 0.0f;
    (void)dequantize_mixed_bit_row(invalid);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
  rejected = false;
  try {
    auto invalid = row;
    invalid.data.pop_back();
    (void)dequantize_mixed_bit_row(invalid);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
  rejected = false;
  try {
    auto invalid = input;
    invalid[0] = std::numeric_limits<float>::quiet_NaN();
    (void)quantize_mixed_bit_row(invalid, {2, 4, 8});
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
}
