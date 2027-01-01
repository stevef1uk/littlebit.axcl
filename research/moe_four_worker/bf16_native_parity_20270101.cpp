// SPDX-License-Identifier: Apache-2.0
// Isolated scalar CPU experiment. This is not a runtime implementation.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <utility>
#include <vector>

namespace {
float unpack(std::uint16_t value) {
  std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

std::uint16_t pack(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu))
    return 0xffffu;
  bits += 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<std::uint16_t>(bits >> 16);
}
}

extern "C" {
void native_convert(const float* input, std::uint16_t* out, int n) {
  for (int i = 0; i < n; ++i) out[i] = pack(input[i]);
}

void native_rms(const std::uint16_t* input, const std::uint16_t* weight,
                std::uint16_t* out, int n, float epsilon) {
  float sum = 0.0f;
  for (int i = 0; i < n; ++i) {
    float x = unpack(input[i]);
    sum += x * x;
  }
  float scale = 1.0f / std::sqrt(sum / static_cast<float>(n) + epsilon);
  for (int i = 0; i < n; ++i) {
    float normalized = unpack(pack(unpack(input[i]) * scale));
    out[i] = pack(normalized * unpack(weight[i]));
  }
}

void native_linear(const std::uint16_t* input, const std::uint16_t* weight,
                   std::uint16_t* out, int rows, int columns) {
  for (int row = 0; row < rows; ++row) {
    float sum = 0.0f;
    for (int column = 0; column < columns; ++column)
      sum += unpack(input[column]) * unpack(weight[row * columns + column]);
    out[row] = pack(sum);
  }
}

void native_silu(const std::uint16_t* input, std::uint16_t* out, int n) {
  for (int i = 0; i < n; ++i) {
    float x = unpack(input[i]);
    out[i] = pack(x / (1.0f + std::exp(-x)));
  }
}

void native_mul(const std::uint16_t* a, const std::uint16_t* b,
                std::uint16_t* out, int n, int scalar_b) {
  for (int i = 0; i < n; ++i)
    out[i] = pack(unpack(a[i]) * unpack(b[scalar_b ? 0 : i]));
}

void native_add(const std::uint16_t* a, const std::uint16_t* b,
                std::uint16_t* out, int n) {
  for (int i = 0; i < n; ++i) out[i] = pack(unpack(a[i]) + unpack(b[i]));
}

void native_route(const std::uint16_t* logits, float* probabilities,
                  std::int64_t* indices, std::uint16_t* weights, int n, int k) {
  float maximum = unpack(logits[0]);
  for (int i = 1; i < n; ++i) maximum = std::max(maximum, unpack(logits[i]));
  float sum = 0.0f;
  for (int i = 0; i < n; ++i) {
    probabilities[i] = std::exp(unpack(logits[i]) - maximum);
    sum += probabilities[i];
  }
  for (int i = 0; i < n; ++i) probabilities[i] /= sum;
  std::vector<std::pair<float, std::int64_t>> queue(n);
  for (int i = 0; i < n; ++i) queue[i] = {probabilities[i], i};
  auto greater = [](const auto& a, const auto& b) { return a.first > b.first; };
  // Match the pinned CPU top-k's algorithm for n=128, k=8; ties are unordered.
  std::nth_element(queue.begin(), queue.begin() + k - 1, queue.end(), greater);
  std::sort(queue.begin(), queue.begin() + k - 1, greater);
  float selected_sum = 0.0f;
  for (int i = 0; i < k; ++i) selected_sum += queue[i].first;
  for (int i = 0; i < k; ++i) {
    indices[i] = queue[i].second;
    weights[i] = pack(queue[i].first / selected_sum);
  }
}
}
