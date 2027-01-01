#include "common/quantization/mixed_bit.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "common/quantization/quant_block.h"

namespace littlebit::common {
namespace {

std::size_t bytes_for_bits(std::uint8_t bits) {
  if (bits != 2 && bits != 4 && bits != 8) {
    throw std::invalid_argument("mixed-bit width must be 2, 4, or 8");
  }
  return static_cast<std::size_t>(bits) * kQuantBlockSize / 8;
}

void validate_input(const std::vector<float>& input) {
  if (input.empty() || input.size() % kQuantBlockSize != 0) {
    throw std::invalid_argument("row must contain complete 32-value blocks");
  }
  for (float value : input) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument("row contains non-finite value");
    }
  }
}

} // namespace

MixedBitRow quantize_mixed_bit_row(const std::vector<float>& input,
                                   const std::vector<std::uint8_t>& bits) {
  validate_input(input);
  if (bits.size() != input.size() / kQuantBlockSize) {
    throw std::invalid_argument("bit width count does not match row");
  }
  MixedBitRow row;
  row.bits = bits;
  row.scales.reserve(bits.size());
  for (std::size_t block = 0; block < bits.size(); ++block) {
    const auto width = bits[block];
    const auto bytes = bytes_for_bits(width);
    const float* values = input.data() + block * kQuantBlockSize;
    const std::size_t offset = row.data.size();
    row.data.resize(offset + bytes, 0);
    if (width == 4) {
      Block encoded{};
      quantize_row_int4(values, &encoded, kQuantBlockSize);
      row.scales.push_back(encoded.scale);
      std::copy(encoded.q, encoded.q + bytes, row.data.begin() + offset);
    } else if (width == 8) {
      std::int8_t encoded[kQuantBlockSize];
      float scale;
      quantize_row_int8(values, encoded, &scale, kQuantBlockSize);
      row.scales.push_back(scale);
      for (int i = 0; i < kQuantBlockSize; ++i) {
        row.data[offset + static_cast<std::size_t>(i)] =
            static_cast<std::uint8_t>(encoded[i]);
      }
    } else {
      float lowest = 0.0f;
      float highest = 0.0f;
      for (int i = 0; i < kQuantBlockSize; ++i) {
        lowest = std::min(lowest, values[i]);
        highest = std::max(highest, values[i]);
      }
      const float scale = std::max({highest, -lowest / 2.0f, 1e-12f});
      row.scales.push_back(scale);
      for (int i = 0; i < kQuantBlockSize; ++i) {
        const int q = std::clamp(
            static_cast<int>(std::nearbyint(values[i] / scale)), -2, 1);
        const auto packed = static_cast<std::uint8_t>(q + 2);
        row.data[offset + static_cast<std::size_t>(i / 4)] |=
            static_cast<std::uint8_t>(packed << (2 * (i % 4)));
      }
    }
  }
  return row;
}

std::vector<float> dequantize_mixed_bit_row(const MixedBitRow& row) {
  if (row.bits.empty() || row.bits.size() != row.scales.size() ||
      row.bits.size() > std::numeric_limits<std::size_t>::max() / kQuantBlockSize) {
    throw std::invalid_argument("invalid mixed-bit metadata");
  }
  std::size_t expected = 0;
  for (std::size_t i = 0; i < row.bits.size(); ++i) {
    const auto bytes = bytes_for_bits(row.bits[i]);
    if (expected > std::numeric_limits<std::size_t>::max() - bytes ||
        !std::isfinite(row.scales[i]) || row.scales[i] <= 0.0f) {
      throw std::invalid_argument("invalid mixed-bit block");
    }
    expected += bytes;
  }
  if (row.data.size() != expected) {
    throw std::invalid_argument("invalid mixed-bit payload size");
  }
  std::vector<float> output(row.bits.size() * kQuantBlockSize);
  std::size_t offset = 0;
  for (std::size_t block = 0; block < row.bits.size(); ++block) {
    const auto width = row.bits[block];
    float* dest = output.data() + block * kQuantBlockSize;
    if (width == 4) {
      Block encoded{};
      encoded.scale = row.scales[block];
      std::copy_n(row.data.begin() + offset, 16, encoded.q);
      dequantize_row_int4(&encoded, dest, kQuantBlockSize);
    } else {
      for (int i = 0; i < kQuantBlockSize; ++i) {
        int q;
        if (width == 2) {
          q = ((row.data[offset + static_cast<std::size_t>(i / 4)] >>
                (2 * (i % 4))) & 3) - 2;
        } else {
          const int value = row.data[offset + static_cast<std::size_t>(i)];
          q = value < 128 ? value : value - 256;
        }
        dest[i] = static_cast<float>(q) * row.scales[block];
      }
    }
    for (int i = 0; i < kQuantBlockSize; ++i) {
      if (!std::isfinite(dest[i])) {
        throw std::invalid_argument("mixed-bit value overflows");
      }
    }
    offset += bytes_for_bits(width);
  }
  return output;
}

MixedBitStats measure_mixed_bit_row(const std::vector<float>& input,
                                    const MixedBitRow& row) {
  validate_input(input);
  const auto decoded = dequantize_mixed_bit_row(row);
  if (input.size() != decoded.size()) {
    throw std::invalid_argument("reference row size does not match");
  }
  double sum_sq = 0.0;
  double max_abs = 0.0;
  for (std::size_t i = 0; i < input.size(); ++i) {
    const double error = std::abs(static_cast<double>(input[i]) - decoded[i]);
    sum_sq += error * error;
    max_abs = std::max(max_abs, error);
  }
  const std::size_t bytes =
      row.data.size() + row.scales.size() * sizeof(float) + row.bits.size();
  return {input.size(), bytes, std::sqrt(sum_sq / input.size()), max_abs};
}

} // namespace littlebit::common
