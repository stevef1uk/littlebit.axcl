// SPDX-License-Identifier: Apache-2.0
// Independent experimental variants; the original harness remains unchanged.
#include "bf16_native_parity_20270101.cpp"

extern "C" void diagnosis_linear(const std::uint16_t* input,
                                 const std::uint16_t* weight,
                                 std::uint16_t* out, double* accumulators,
                                 int rows, int columns, int variant) {
  for (int row = 0; row < rows; ++row) {
    const std::uint16_t* w = weight + row * columns;
    float result = 0.0f;
    double wide = 0.0;
    if (variant == 5) {
      for (int i = 0; i < columns; ++i)
        wide += static_cast<double>(unpack(input[i])) * static_cast<double>(unpack(w[i]));
      result = static_cast<float>(wide);
    } else if (variant == 6) {
      for (int i = 0; i < columns; ++i)
        result = std::fma(unpack(input[i]), unpack(w[i]), result);
    } else {
      const int lanes = variant == 2 ? 2 : variant == 3 ? 4 : variant == 4 ? 8 : 1;
      float sums[8] = {};
      for (int j = 0; j < columns; ++j) {
        const int i = variant == 1 ? columns - 1 - j : j;
        sums[i % lanes] += unpack(input[i]) * unpack(w[i]);
      }
      result = sums[0];
      for (int lane = 1; lane < lanes; ++lane) result += sums[lane];
    }
    out[row] = pack(result);
    accumulators[row] = variant == 5 ? wide : static_cast<double>(result);
  }
}
